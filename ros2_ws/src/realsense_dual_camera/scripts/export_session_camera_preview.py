#!/usr/bin/env python3
"""Export synchronized RGB/depth PNG previews from a session's RealSense bag."""
import argparse
import csv
import json
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import yaml

from generate_session_pointclouds import decode_color, decode_depth


def write_png(path, rgb):
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    height, width, _ = rgb.shape
    def chunk(kind, payload):
        return struct.pack('>I', len(payload)) + kind + payload + struct.pack('>I', zlib.crc32(kind + payload))
    rows = b''.join(b'\0' + row.tobytes() for row in rgb)
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(rows, 1)) + chunk(b'IEND', b''))


def depth_rgb(depth, max_depth):
    t = np.clip(depth.astype(np.float32) * .001 / max_depth, 0, 1)
    rgb = np.stack((np.clip(1.5 - abs(4*t-3), 0, 1),
                    np.clip(1.5 - abs(4*t-2), 0, 1),
                    np.clip(1.5 - abs(4*t-1), 0, 1)), axis=-1)
    rgb[depth == 0] = 0
    return (rgb * 255).astype(np.uint8)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--output', type=Path, help='Default: SESSION/realsense/camera_preview')
    parser.add_argument('--max-depth-m', type=float, default=2.0)
    args = parser.parse_args(argv)
    if args.max_depth_m <= 0:
        parser.error('--max-depth-m must be positive')
    session = args.session.resolve()
    output = args.output or session / 'realsense/camera_preview'
    output.mkdir(parents=True, exist_ok=True)
    source = output / 'source.json'
    if source.exists() and json.loads(source.read_text())['session'] != str(session):
        raise ValueError('Cache belongs to a different session')
    source.write_text(json.dumps({'session': str(session), 'depth_range_m': args.max_depth_m}))
    calibration = yaml.safe_load((session / 'realsense/factory_calibration.yaml').read_text())
    namespace = calibration.get('camera_namespace', 'realsense').strip('/')
    requests = {}
    entries = []
    with (session / 'synchronization/realsense_by_frame.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row.get('dataset_valid') != '1':
                continue
            for camera in ('d415', 'd435'):
                for kind in ('color', 'depth'):
                    prefix = f'{camera}_{kind}'
                    # Export nearest images too, without changing their timing validity.
                    # Playback labels these explicitly and keeps clouds strictly gated.
                    if not row.get(prefix + '_index'):
                        continue
                    index = int(row[prefix + '_index'])
                    if index < 0:
                        continue
                    relative = f'{camera}/{kind}_{index:08d}.png'
                    key = (camera, kind, index)
                    requests[key] = relative
                    entries.append(dict(frame_index=row['frame_index'], camera=camera, stream=kind, path=relative))
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(session / 'realsense/raw_bag'), storage_id='mcap'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
    topics = {f'/{namespace}/{camera}/{suffix}': (camera, kind)
              for camera in ('d415', 'd435') for kind, suffix in (('color', 'color/image_raw'), ('depth', 'depth/image_rect_raw'))}
    bag_types = reader.get_all_topics_and_types()
    mocap_topics = {t.name for t in bag_types if t.type == 'mocap4r2_msgs/msg/RigidBodies'}
    types = {t.name: get_message(t.type) for t in bag_types if t.name in topics or t.name in mocap_topics}
    mapping_path = session / 'realsense/camera_mapping.json'
    mapping = json.loads(mapping_path.read_text()) if mapping_path.is_file() else {}
    camera_ids = {str(mapping[c]) for c in ('d415', 'd435') if c in mapping}
    (output / 'mocap').mkdir(exist_ok=True)
    pose_stream = (output / 'mocap/rigid_bodies_raw.csv.tmp').open('w', newline='')
    marker_stream = (output / 'mocap/rigid_body_markers_raw.csv.tmp').open('w', newline='')
    pose_writer = csv.writer(pose_stream)
    marker_writer = csv.writer(marker_stream)
    pose_writer.writerow(('msg_stamp_sec','msg_stamp_nanosec','rigid_body_name','x','y','z','qx','qy','qz','qw','marker_count'))
    marker_writer.writerow(('msg_stamp_sec','msg_stamp_nanosec','rigid_body_name','marker_index','x','y','z'))
    counters = {topic: 0 for topic in topics}
    done = set()
    for camera in ('d415', 'd435'):
        (output / camera).mkdir(exist_ok=True)
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic in mocap_topics:
            message = deserialize_message(data, types[topic])
            for body in message.rigidbodies:
                if body.rigid_body_name not in camera_ids:
                    continue
                stamp = message.header.stamp
                p, q = body.pose.position, body.pose.orientation
                pose_writer.writerow((stamp.sec,stamp.nanosec,body.rigid_body_name,p.x,p.y,p.z,q.x,q.y,q.z,q.w,len(body.markers)))
                for marker in body.markers:
                    p = marker.translation
                    marker_writer.writerow((stamp.sec,stamp.nanosec,body.rigid_body_name,marker.marker_index,p.x,p.y,p.z))
            continue
        if topic not in topics:
            continue
        camera, kind = topics[topic]
        index = counters[topic]
        counters[topic] += 1
        key = (camera, kind, index)
        if key not in requests:
            continue
        message = deserialize_message(data, types[topic])
        rgb = decode_color(message) if kind == 'color' else depth_rgb(decode_depth(message), args.max_depth_m)
        write_png(output / requests[key], rgb)
        done.add(key)
        if len(done) % 500 == 0:
            print(f'Exported {len(done)}/{len(requests)} images', flush=True)
    pose_stream.close()
    marker_stream.close()
    if len(done) != len(requests):
        raise RuntimeError(f'Missing {len(requests)-len(done)} requested images; no new manifest written')
    for name in ('rigid_bodies_raw.csv', 'rigid_body_markers_raw.csv'):
        (output / 'mocap' / (name + '.tmp')).replace(output / 'mocap' / name)
    temporary = output / 'frames.csv.tmp'
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('frame_index', 'camera', 'stream', 'path'))
        writer.writeheader()
        writer.writerows(entries)
    temporary.replace(output / 'frames.csv')
    print(f'Saved {len(done)} preview images to {output}')


if __name__ == '__main__':
    main()
