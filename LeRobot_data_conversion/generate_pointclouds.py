#!/usr/bin/env python3
"""Reconstruct XYZ clouds from this dataset's native LeRobot Parquet rows (no ROS)."""
import argparse
import io
import json
import threading
from collections import deque
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
import pyrealsense2 as rs
from PIL import Image


def scalar(value):
    return np.asarray(value).item()


def read_rows(root, camera, episode=None, frame=None):
    """Read only the requested camera and metadata; never decode RGB video."""
    table = ds.dataset(str(Path(root) / 'data'), format='parquet')
    columns = [k for k in table.schema.names if k in
               ('episode_index', 'frame_index', 'timestamp') or
               k == f'observation.images.{camera}_depth' or
               (k.startswith('observation.meta.') and camera in k)]
    predicate = None
    for key, value in [('episode_index', episode), ('frame_index', frame)]:
        if value is not None:
            term = ds.field(key) == value
            predicate = term if predicate is None else predicate & term
    for batch in table.scanner(columns=columns, filter=predicate, batch_size=8,
                              batch_readahead=1, fragment_readahead=1).to_batches():
        yield from batch.to_pylist()


class ReusableGeometry:
    """One CPU RealSense processor, owned by one worker and reused across frames."""
    def __init__(self, row, features, camera, map_color):
        self.device = rs.software_device()
        self.sensor = self.device.add_sensor('LeRobot offline')
        self.profiles = {}
        self.map_color = map_color
        self.number = 0
        prefix = f'observation.meta.{camera}_'
        for uid, stream in enumerate(('depth', 'color') if map_color else ('depth',), 1):
            key = f'observation.images.{camera}' + ('_depth' if stream == 'depth' else '')
            height, width = features[key]['shape'][:2]
            k = np.asarray(row[prefix + stream + '_intrinsics']).reshape(3, 3)
            if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
                raise ValueError(f'Invalid {stream} intrinsics')
            intr = rs.intrinsics()
            intr.width, intr.height = width, height
            intr.fx, intr.fy, intr.ppx, intr.ppy = k[0,0], k[1,1], k[0,2], k[1,2]
            intr.model, intr.coeffs = rs.distortion.none, [0.0]*5
            spec = rs.video_stream()
            spec.type = rs.stream.depth if stream == 'depth' else rs.stream.color
            spec.uid, spec.width, spec.height, spec.fps = uid, width, height, 30
            spec.bpp = 2 if stream == 'depth' else 3
            spec.fmt = rs.format.z16 if stream == 'depth' else rs.format.rgb8
            spec.intrinsics = intr
            self.profiles[stream] = self.sensor.add_video_stream(spec).as_video_stream_profile()
        if map_color:
            self.transform = np.linalg.inv(np.asarray(row[prefix+'depth_from_color']).reshape(4,4)).astype(np.float32)
            extr = rs.extrinsics()
            extr.rotation = self.transform[:3,:3].flatten(order='F').tolist()
            extr.translation = self.transform[:3,3].tolist()
            self.profiles['depth'].register_extrinsics_to(self.profiles['color'], extr)
        self.queue = rs.frame_queue(2)
        self.sensor.open(list(self.profiles.values()))
        try:
            self.sensor.start(self.queue)
        except BaseException:
            self.sensor.close()
            raise
        try:
            self.pc = rs.pointcloud()
            self.pc.set_option(rs.option.filter_magnitude, 1)
            if map_color:
                h,w = features[f'observation.images.{camera}']['shape'][:2]
                self.color = np.zeros((h,w,3), np.uint8)
                self.color_frame = self.publish('color', self.color)
                self.pc.map_to(self.color_frame)
        except BaseException:
            self.close()
            raise

    def publish(self, stream, pixels):
        frame = rs.software_video_frame()
        frame.pixels = pixels
        frame.stride, frame.bpp = pixels.strides[0], 2 if stream == 'depth' else 3
        frame.timestamp, frame.frame_number = self.number*1000/30, self.number+1
        frame.domain = rs.timestamp_domain.hardware_clock
        frame.profile = self.profiles[stream]
        frame.depth_units = 0.001
        self.sensor.on_video_frame(frame)
        return self.queue.wait_for_frame()

    def calculate(self, depth):
        self.number += 1
        pixels = np.ascontiguousarray(depth, dtype=np.uint16)
        frame = self.publish('depth', pixels)
        points = self.pc.calculate(frame.as_depth_frame())
        xyz = np.asarray(points.get_vertices()).view(np.float32).reshape(-1,3).copy()
        uv = np.asarray(points.get_texture_coordinates()).view(np.float32).reshape(-1,2).copy() if self.map_color else None
        color_z = xyz @ self.transform[2,:3] + self.transform[2,3] if self.map_color else None
        return xyz, uv, color_z

    def close(self):
        self.sensor.stop()
        self.sensor.close()

class GeometryCache:
    """Own one processor per thread; rebuild when calibration changes.

    Close only after worker tasks have stopped (including on failure).
    """
    def __init__(self):
        self.local = threading.local()
        self.contexts = {}
        self.lock = threading.Lock()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for context in self.contexts.values():
            context.close()
        self.contexts.clear()

    def __call__(self, depth, row, features, camera, map_color):
        prefix = f'observation.meta.{camera}_'
        streams = ('depth', 'color') if map_color else ('depth',)
        key = (camera, map_color)
        for stream in streams:
            image_key = f'observation.images.{camera}' + ('_depth' if stream == 'depth' else '')
            key += (tuple(features[image_key]['shape']),
                    tuple(row[prefix + stream + '_intrinsics']),
                    tuple(row[prefix + stream + '_distortion']))
        if map_color:
            key += (tuple(row[prefix + 'depth_from_color']),)
        if getattr(self.local, 'key', None) != key:
            thread = threading.get_ident()
            with self.lock:
                old = self.contexts.pop(thread, None)
            self.local.key = None
            if old is not None:
                old.close()
            context = ReusableGeometry(row, features, camera, map_color)
            self.local.context, self.local.key = context, key
            with self.lock:
                self.contexts[thread] = context
        return self.local.context.calculate(depth)


def realsense_geometry(depth, row, features, camera, map_color):
    # Standalone callers retain the simple one-frame API.
    with GeometryCache() as geometry:
        return geometry(depth, row, features, camera, map_color)


def bounded_map(function, rows, workers):
    """Keep at most 2 * workers frames in flight; propagate errors to the CLI."""
    if workers < 1:
        raise ValueError('workers must be positive')
    if workers == 1:
        for row in rows:
            yield function(row)
        return
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        try:
            for row in rows:
                if len(pending) >= 2 * workers:
                    yield pending.popleft().result()
                pending.append(executor.submit(function, row))
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


def reconstruct(row, features, root, camera, reference='camera',
                keep_untextured=False, max_depth_m=0, geometry=None):
    """Return float32 XYZ in metres, or None for a flagged invalid frame.

    The released dataset has zero distortion. Reject other calibration rather
    than silently applying pinhole geometry to distorted images.
    """
    prefix = f'observation.meta.{camera}_'
    if not scalar(row[prefix + 'depth_valid']):
        return None
    if reference == 'world' and not scalar(row[prefix + 'depth_pose_valid']):
        return None
    key = f'observation.images.{camera}_depth'
    if features[key]['info']['depth_unit'] != 'mm':
        raise ValueError('Expected native depth in millimetres')
    streams = ('depth',) if keep_untextured else ('depth', 'color')
    for stream in streams:
        distortion = np.asarray(row[prefix + stream + '_distortion'])
        if not np.isfinite(distortion).all() or np.any(distortion != 0):
            raise ValueError(f'{camera} {stream}: nonzero/invalid distortion is unsupported')
    encoded = row[key]
    source = io.BytesIO(encoded['bytes']) if encoded.get('bytes') is not None else Path(root) / encoded['path']
    with Image.open(source) as image:
        depth = np.asarray(image)
    # Older Pillow versions decode 16-bit PNG as int32 (mode I).
    if depth.ndim != 2 or depth.dtype.kind not in 'ui' or depth.min() < 0 or depth.max() > 65535:
        raise ValueError('Expected a native uint16 depth PNG')
    if list(depth.shape) != features[key]['shape'][:2]:
        raise ValueError('Depth image and declared dimensions differ')
    xyz, uv, color_z = (geometry or realsense_geometry)(depth, row, features, camera, not keep_untextured)
    keep = depth.ravel() > 0
    if max_depth_m > 0:
        keep &= xyz[:, 2] <= max_depth_m
    if not keep_untextured:
        keep &= ((color_z > 0) & np.isfinite(uv).all(axis=1) &
                 (uv[:, 0] >= 0) & (uv[:, 0] < 1) &
                 (uv[:, 1] >= 0) & (uv[:, 1] < 1))
    xyz = xyz[keep]
    if reference == 'world':
        transform = np.asarray(row[f'observation.meta.world_from_{camera}_depth'],
                               dtype=np.float64).reshape(4, 4)
        if not np.isfinite(transform).all() or not np.allclose(transform[3], [0, 0, 0, 1]):
            raise ValueError('Invalid world pose')
        xyz = xyz.astype(np.float64) @ transform[:3, :3].T + transform[:3, 3]
    return np.ascontiguousarray(xyz, dtype='<f4')


def write_cloud(path, xyz, metadata):
    # Exclusive creation prevents accidental replacement of previous results.
    with path.open('xb') as stream:
        if path.suffix == '.npz':
            np.savez_compressed(stream, xyz=xyz, **metadata)
        else:
            header = ('ply\nformat binary_little_endian 1.0\n'
                      f'comment reference_frame {metadata["reference_frame"]}\ncomment units metres\n'
                      f'element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
            stream.write(header.encode('ascii'))
            stream.write(xyz.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path, help='One session folder containing meta/info.json and data/')
    parser.add_argument('--camera', choices=['d415', 'd435'], required=True)
    parser.add_argument('--workers', type=int, default=1, help='CPU workers (1-32, default: 1); each reuses its own RealSense processor')
    parser.add_argument('--episode', type=int)
    parser.add_argument('--frame', type=int, help='Frame index within --episode')
    parser.add_argument('--reference', choices=['camera', 'world'], default='camera')
    parser.add_argument('--keep-untextured', action='store_true', help='Include depth points outside the RGB field of view')
    parser.add_argument('--max-depth-m', type=float, default=0, help='0 disables range filtering')
    parser.add_argument('--format', choices=['npz', 'ply'], default='npz')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error('--workers must be between 1 and 32')
    if args.frame is not None and args.episode is None:
        parser.error('--frame requires --episode')
    if not np.isfinite(args.max_depth_m) or args.max_depth_m < 0:
        parser.error('--max-depth-m must be finite and nonnegative')
    features = json.loads((args.dataset / 'meta/info.json').read_text())['features']
    args.output.mkdir(parents=True, exist_ok=True)
    def export_row(row):
        xyz = reconstruct(row, features, args.dataset, args.camera, args.reference,
                          args.keep_untextured, args.max_depth_m, geometry=geometry)
        if xyz is None:
            return None
        episode, frame = int(scalar(row['episode_index'])), int(scalar(row['frame_index']))
        name = f'{args.camera}_episode_{episode:06d}_frame_{frame:06d}_{args.reference}.{args.format}'
        metadata = dict(episode_index=episode, frame_index=frame,
                        timestamp=scalar(row['timestamp']), camera=args.camera,
                        depth_stamp_ns=scalar(row[f'observation.meta.{args.camera}_depth_stamp_ns']),
                        reference_frame='optitrack_world' if args.reference == 'world' else f'{args.camera}_depth_optical_frame',
                        units='m')
        write_cloud(args.output / name, xyz, metadata)
        return name, len(xyz)

    written = skipped = 0
    rows = read_rows(args.dataset, args.camera, args.episode, args.frame)
    with GeometryCache() as geometry:
        with closing(bounded_map(export_row, rows, args.workers)) as results:
            for result in results:
                if result is None:
                    skipped += 1
                else:
                    name, count = result
                    written += 1
                    print(f'{name}: {count} points', flush=True)
    print(f'Written: {written}; skipped (invalid depth/pose): {skipped}')
    if not written:
        raise SystemExit('No clouds generated: check episode/frame and validity flags.')


if __name__ == '__main__':
    main()
