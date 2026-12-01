#!/usr/bin/env python3
"""Offline, non-destructive acquisition-session to Open-H / LeRobot v3 exporter."""
import argparse
import csv
import io
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm
from force_source import resolve_force_source, force_provenance

PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT / 'third_party/open-h-embodiment'
sys.path.insert(0, str(PROJECT/'ros2_ws/src/clarius_ros2/scripts'))
from contact_labels import session_contact, POLICY as CONTACT_POLICY
SESSIONS_ROOT = PROJECT.parent / 'output'
POSE = ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw']
WRENCH = [f'force_{a}_mean_n' for a in 'xyz'] + [f'torque_{a}_mean_nm' for a in 'xyz']
IMU = ['gx', 'gy', 'gz', 'ax', 'ay', 'az', 'mx', 'my', 'mz', 'qx', 'qy', 'qz', 'qw']


def parse_operator_id(value):
    """Accept numeric session labels such as '004' without altering the source JSON."""
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if value is not None and (type(value) is not int or not 0 <= value < 2**63):
        raise ValueError('session.json operator_id must be a nonnegative int64, a decimal digit string, or null')
    return value


def rows(path):
    if not path.exists():
        return []
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def indexed(path):
    return {int(r['frame_index']): r for r in rows(path)}


def vector(row, names):
    try:
        v = np.array([float(row[k]) for k in names], dtype=np.float32)
        return v if np.isfinite(v).all() else None
    except (KeyError, ValueError, TypeError):
        return None


def matrix(p):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(p[3:]).as_matrix()
    t[:3, 3] = p[:3]
    return t


def pose(t):
    return np.r_[t[:3, 3], Rotation.from_matrix(t[:3, :3]).as_quat()].astype('float32')


def action(a, b):
    delta = np.linalg.solve(matrix(a), matrix(b))
    return np.r_[delta[:3, 3], Rotation.from_matrix(delta[:3, :3]).as_rotvec()].astype('float32')


def inspect(session):
    frames = rows(session / 'clarius/processed/frame_metadata.csv')
    mapping = indexed(session / 'synchronization/frame_time_mapping.csv')
    mocap = {int(r['frame_index']): r for r in rows(session / 'mocap/rigid_bodies_by_frame.csv') if r['role'] == 'probe'}
    force = indexed(resolve_force_source(session)['directory'] / 'force_by_frame.csv')
    contact_labels = session_contact(session, resolve_force_source(session)['directory']/'force_by_frame.csv')
    imu = indexed(session / 'imu/imu_by_frame.csv')
    cameras = indexed(session / 'synchronization/realsense_by_frame.csv')
    accepted, rejected = [], {}
    first_frame_by_timestamp, duplicate_timestamps = {}, []
    def reject(why):
        rejected[why] = rejected.get(why, 0) + 1
    for f in frames:
        i = int(f['frame_index'])
        m = mocap.get(i, {})
        tm = mapping.get(i, {})
        # Keep the first recorded frame, even if it later fails another check.
        # Never replace it with a later image carrying the same source time.
        ts = tm.get('association_timestamp_ns') or m.get('frame_synchronized_timestamp_ns')
        if ts and tm.get('clock_mapping_valid', '1') == '1':
            stamp = int(ts)
            if stamp in first_frame_by_timestamp:
                duplicate_timestamps.append(dict(
                    association_timestamp_ns=stamp,
                    first_source_frame_index=first_frame_by_timestamp[stamp],
                    discarded_source_frame_index=i))
                reject('duplicate_association_timestamp'); continue
            first_frame_by_timestamp[stamp] = i
        p = vector(m, POSE)
        if f.get('dataset_valid', '1') != '1':
            reject('not_dataset'); continue
        if m.get('pose_valid') != '1' or p is None or np.linalg.norm(p[3:]) < 1e-6:
            reject('invalid_probe_pose'); continue
        if not (session / f['path']).is_file():
            reject('missing_image'); continue
        # Reuse the acquisition's FINAL association time; never reapply offsets.
        if not ts or tm.get('clock_mapping_valid', '1') != '1':
            reject('missing_valid_association_time'); continue
        # Preserve recorded quaternion components; Rotation normalizes only for derived actions.
        accepted.append(dict(index=i, contact_label=contact_labels.get(i, -1), stamp=int(ts), frame=f, pose=p, body=m['rigid_body_name'], force=force.get(i, {}), imu=imu.get(i, {}), cameras=cameras.get(i, {})))
    stamps = np.array([r['stamp'] for r in accepted], dtype=np.int64)
    if len(stamps) > 1 and np.any(np.diff(stamps) <= 0):
        raise ValueError('Source association timestamps must be strictly increasing; repair acquisition mapping first')
    dt = np.diff(stamps) / 1e9
    report = dict(session=str(session), force_compensation=force_provenance(session), source_frames=len(frames), usable_frames=len(accepted), rejected=rejected,
        session_json_present=(session/'session.json').exists(),
        timestamp_source='final association mapping, falling back to mocap frame_synchronized_timestamp_ns',
        duplicate_timestamp_policy='keep first frame in recorded CSV order; discard subsequent frames with the same valid association timestamp; originals unchanged',
        duplicate_timestamp_frames=duplicate_timestamps,
        measured_median_fps=float(1/np.median(dt)) if len(dt) else None,
        interval_ms_percentiles=np.percentile(dt*1000, [0, 50, 95, 100]).tolist() if len(dt) else [],
        valid_force_frames=sum(vector(r['force'], WRENCH) is not None and int(r['force'].get('sample_count') or 0)>0 for r in accepted),
        valid_imu_frames=sum(r['imu'].get('imu_valid') == '1' for r in accepted),
        realsense_bag_present=(session/'realsense/raw_bag').exists(),
        camera_association_rows=len(cameras))
    return accepted, report


def timeline(records, fps, tolerance_ms, max_repeat_ms=68):
    """Select nearest whole bundles; split the fixed grid at unfillable slots."""
    if not records:
        return []
    stamps = np.array([r['stamp'] for r in records], dtype=np.int64)
    count = int(np.floor((int(stamps[-1])-int(stamps[0]))/1e9*fps))+1
    grid = int(stamps[0]) + np.rint(np.arange(count)*1e9/fps).astype(np.int64)
    episodes, episode = [], []
    for target in grid:
        j = int(np.searchsorted(stamps, target))
        candidates = [k for k in (j-1, j) if 0 <= k < len(stamps)]
        nearest = min(candidates, key=lambda k: abs(int(stamps[k])-int(target)))
        gap_filled = abs(int(stamps[nearest])-int(target)) > tolerance_ms*1e6
        if gap_filled and abs(int(stamps[nearest])-int(target)) > max_repeat_ms*1e6:
            if episode:
                episodes.append(episode)
                episode = []
            continue
        # Copy to attach per-output-slot status without changing the source record.
        episode.append(({**records[nearest], 'gap_filled': gap_filled}, int(target)))
    if episode:
        episodes.append(episode)
    return episodes


def action_is_valid(episode, index, fps):
    """Do not turn omitted observations into a measured one-step action."""
    if index + 1 == len(episode):
        return False
    current, target = episode[index]
    following, next_target = episode[index + 1]
    return (not current.get('gap_filled', False) and
            not following.get('gap_filled', False) and
            next_target - target <= round(1e9 / fps) + 1 and
            following['index'] - current['index'] == 1)


def read_us(session, row):
    path = (session/row['path']).resolve()
    if not path.is_relative_to(session):
        raise ValueError('Frame path escapes session')
    w, h = int(row['width']), int(row['height'])
    if path.suffix == '.rgba':
        a = np.fromfile(path, dtype=np.uint8).reshape(h, w, 4)[:, :, :3].copy()
    else:
        with Image.open(path) as im:
            a = np.asarray(im.convert('RGB'))
    if a.shape != (h, w, 3):
        raise ValueError(f'Unexpected image shape: {path}')
    return a


def camera_cache(session, episodes, destination, mode, selected=None, invalid_policy="error", workers=4):
    """Decode each requested MCAP image once to disk. Depth stays uint16 PNG."""
    if mode == 'off': return {}, {}, {}
    has_bag = (session/'realsense/raw_bag').exists()
    if not has_bag:
        if mode == 'required': raise ValueError('RealSense recording required but absent')
        return {}, {}, {}
    import yaml
    factory = session/'realsense/factory_calibration.yaml'
    if not factory.exists():
        raise ValueError('RealSense bag exists but factory calibration is missing; provide a completed session or explicitly --cameras off')
    calibration = yaml.safe_load(factory.read_text())
    cams = calibration.get('cameras', {})
    if selected:
        if set(selected)-set(cams): raise ValueError('Selected camera missing from factory calibration')
        cams = {c: cams[c] for c in selected}
    if not cams: raise ValueError('Empty factory camera calibration')
    namespace = calibration.get('camera_namespace', 'realsense').strip('/')
    needed = {}
    for ep in episodes:
        for record, _ in ep:
            r = record['cameras']
            for cam in cams:
                for kind in ('color', 'depth'):
                    if r.get(f'{cam}_{kind}_association_valid') != '1':
                        if invalid_policy == 'mask': continue
                        raise ValueError(f'Invalid/missing {cam} {kind} association for US frame {record["index"]}; explicitly disable cameras or fix associations')
                    needed[(cam, kind, int(r[f'{cam}_{kind}_index']))] = None
    sys.path.insert(0, str(PROJECT/'ros2_ws/src/realsense_dual_camera/scripts'))
    from generate_session_pointclouds import decode_color, decode_depth
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(session/'realsense/raw_bag'), storage_id='mcap'), rosbag2_py.ConverterOptions('cdr','cdr'))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types() if t.type == 'sensor_msgs/msg/Image'}
    topics = {}
    for cam in cams:
        if not all(k in cams[cam] for k in ('color', 'depth', 'depth_to_color')):
            raise ValueError(f'Incomplete factory calibration for {cam}')
        topics[f'/{namespace}/{cam}/color/image_raw'] = (cam, 'color')
        topics[f'/{namespace}/{cam}/depth/image_rect_raw'] = (cam, 'depth')
    counters = {t: 0 for t in topics}
    shapes = {cam:(int(c['color']['height']),int(c['color']['width']),3) for cam,c in cams.items()}
    intrinsics = {}
    destination.mkdir(parents=True)
    def save_png(arr, path):
        Image.fromarray(arr).save(path, compress_level=1)
        return path

    # Bound queued arrays so long recordings cannot exhaust memory.
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool, tqdm(total=len(needed), desc='Camera cache', unit='image') as progress:
        def finish_one():
            key, future = pending.popleft()
            needed[key] = future.result()
            progress.update(1)

        while reader.has_next():
            topic, data, _ = reader.read_next()
            if topic not in topics: continue
            cam, kind = topics[topic]
            index = counters[topic]; counters[topic] += 1
            key = (cam, kind, index)
            if key not in needed: continue
            msg = deserialize_message(data, types[topic])
            arr = decode_color(msg) if kind == 'color' else decode_depth(msg)
            path = destination/f'{cam}_{kind}_{index:08d}.png'
            shapes[cam] = arr.shape if kind == 'color' else shapes.get(cam)
            pending.append((key, pool.submit(save_png, arr, path)))
            if len(pending) >= 2 * workers:
                finish_one()
        while pending:
            finish_one()
        missing = sum(path is None for path in needed.values())
        if missing:
            tqdm.write(f'Camera cache: {missing} requested images absent from bag')
    if invalid_policy != 'mask' and any(p is None for p in needed.values()): raise ValueError('Associated camera frame absent from MCAP')
    for cam, c in cams.items():
        color = c['color']
        # Preserve full factory schema, including distortion, alongside this normalized view.
        k = color['K']
        intrinsics[f'observation.images.{cam}'] = dict(model='pinhole', width=color['width'], height=color['height'], fx=k[0], fy=k[4], cx=k[2], cy=k[5], distortion_model='opencv_radtan' if color['distortion_model'] == 'plumb_bob' else color['distortion_model'], distortion_coeffs=color['D'])
    return needed, shapes, intrinsics


def feature(names, dtype='float32'):
    return dict(dtype=dtype, shape=(len(names),), names=names)


def archive_calibration(session, root, extras, intrinsics):
    """Preserve calibration assets without duplicating recorded sensor tables."""
    import yaml
    dest = root/'meta/calibration'
    dest.mkdir(parents=True)
    if (session/'calibration').is_dir():
        shutil.copytree(session/'calibration', dest/'acquisition')
    camera = {'schema_version': 1, 'intrinsics': intrinsics, 'recorded_files': {}}
    for src in sorted((session/'realsense').glob('*')):
        if src.is_file() and src.suffix in ('.json', '.yaml', '.yml'):
            camera['recorded_files'][src.name] = yaml.safe_load(src.read_text())
    (dest/'camera.json').write_text(json.dumps(camera, indent=2))
    if intrinsics:
        (dest/'camera_intrinsics.json').write_text(json.dumps(intrinsics, indent=2))
    force_source = resolve_force_source(session)
    for directory, target in [(session/'force_sensor', dest/'force_sensor'),
                              *([(force_source['directory'], dest/'force_compensation_override')]
                                if force_source['override'] else [])]:
        for src in sorted(directory.glob('*')):
            if src.is_file() and src.suffix in ('.json', '.yaml', '.yml'):
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target/src.name)
    for i, src in enumerate(extras):
        target = dest/'additional'/f'{i:02d}_{src.name}'
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)



def write_metadata(session, out, episodes, session_metadata):
    """Index recorded metadata without inventing frame names or calibration values."""
    import yaml
    def load_yaml(relative):
        path = session / relative
        return yaml.safe_load(path.read_text()) if path.exists() else {}
    transforms = load_yaml('calibration/transforms.yaml') or {}
    names = transforms.get('frames', {})
    selected = [r for ep in episodes for r,_ in ep]
    def values(records, key):
        return sorted({str(r[key]) for r in records if r.get(key) not in (None, '')})
    compensation = force_provenance(session)
    plane_path = out/'meta/calibration/acquisition/probe_image_plane_calibration.json'
    image_plane_calibration = {
        'available': plane_path.is_file(),
        'path': str(plane_path.relative_to(out)) if plane_path.is_file() else None,
        'applied_to_exported_state': False,
    }
    if plane_path.is_file():
        plane = json.loads(plane_path.read_text())
        for key in ('source_frame', 'target_frame', 'convention', 'translation_unit',
                    'status', 'temporal_offset_seconds', 'temporal_offset_applied'):
            image_plane_calibration[key] = plane.get(key)
    frame_metadata = {
        'schema_version': 1,
        'acquisition_method': 'freehand acquisition',
        'robot_commands_recorded': False,
        'image_plane_calibration': image_plane_calibration,
        'calibrations_applied': False,
        'pose_convention': 'T_parent_child maps child coordinates into parent coordinates: p_parent = T_parent_child @ p_child',
        'recorded_frame_names': names,
        'features': {
            'observation.state': {'reference_convention':'OptiTrack world', 'reference_frame':names.get('optitrack_world_frame'),
                'tracked_rigid_body_names': sorted({r['body'] for r in selected}), 'origin':'recorded rigid-body origin',
                'position_units':'m', 'rotation':'quaternion xyzw, recorded values', 'dataset_feature':'observation.state'},
            'action': {'derived':True,'expression_frame':'OptiTrack world',
                'definition':'next exported measured probe rigid-body pose; not a commanded robot action',
                'translation_units':'m','rotation':'absolute quaternion xyzw',
                'gripper':'0 = not applicable; no gripper on freehand probe',
                'invalid_action':'current pose hold placeholder with action_valid=0'},
            'observation.meta.force_torque': {'expression_frame_ids':values([r['force'] for r in selected], 'force_frame_id'),
                'units':['N','N m'],'torque_reference_point':None,'dataset_feature':'observation.meta.force_torque'},
            'observation.meta.contact_force_torque': {'expression_frame_ids':values([r['force'] for r in selected], 'force_frame_id'),
                'units':['N','N m'],'torque_reference_point':None,'source':compensation['source'], 'processing':compensation['label'],
                'compensation_metadata':compensation},
            'observation.meta.imu': {'recorded_frame_ids':values(rows(session/'imu/imu.csv'), 'imu_frame_id'),
                'configured_frame':names.get('imu_frame'), 'units':'unchanged acquisition units'},
            'observation.images.ultrasound': {'recorded_frame_ids':values([r['frame'] for r in selected], 'image_frame_id')},
        },
        'unknown_values':'null or empty list means not available from the recorded source, not an assumed frame',
        'calibration_sources':[str(p.relative_to(out)) for p in sorted((out/'meta/calibration').rglob('*'))
            if p.is_file()],
    }
    camera = load_yaml('realsense/factory_calibration.yaml') or {}
    for cam, info in camera.get('cameras', {}).items():
        frame_metadata['features'][f'observation.images.{cam}'] = {'optical_frame':info.get('color',{}).get('frame_id'), 'geometry':'native color'}
        frame_metadata['features'][f'depth/{cam}'] = {'optical_frame':info.get('depth',{}).get('frame_id'), 'geometry':'native depth, not reprojected', 'depth_scale_m':0.001}
    sound = values([r['frame'] for r in selected], 'speed_of_sound_m_s')
    metadata = {'schema_version':1, 'session_metadata':session_metadata,
        'acquisition_method': 'freehand acquisition',
        'robot_commands_recorded': False,
        'action_source': 'derived next measured probe pose; not a robot command',
        'image_plane_calibration': image_plane_calibration,
        'imaging_parameters':session_metadata.get('imaging_parameters'),
        'sound_speed':{'recorded_values':sound, 'dataset_feature':'observation.meta.speed_of_sound_m_s',
            'meaning':'recorder-requested speed of sound; 0 means no override requested, not 0 m/s; no default inferred',
            'per_frame_feature':'observation.meta.speed_of_sound_m_s' if sound else None,
            'missing_samples':'zero placeholder with speed_of_sound_present=0'},
        'calibrations':'Calibration assets are retained in meta/calibration; no additional transformations, tare or compensation are applied during export. See coordinate_frames.json for effective force processing.'}
    (out/'meta/coordinate_frames.json').write_text(json.dumps(frame_metadata,indent=2))
    (out/'meta/acquisition_metadata.json').write_text(json.dumps(metadata,indent=2))


def rgb_encoder(codec, shapes, fps):
    """Probe actual encoding, not just whether FFmpeg lists the codec."""
    import av
    from lerobot.configs.video import RGBEncoderConfig
    candidates = ['h264_nvenc', 'h264'] if codec == 'auto' else [codec]
    for candidate in candidates:
        try:
            config = RGBEncoderConfig(vcodec=candidate, preset='fast' if candidate == 'h264' else None)
            for h, w, _ in set(shapes.values()):
                with av.open(io.BytesIO(), mode='w', format='mp4') as container:
                    stream = container.add_stream(config.vcodec, rate=fps, options=config.get_codec_options(2, as_strings=True))
                    stream.width, stream.height = w, h
                    stream.pix_fmt = config.pix_fmt
                    frame = av.VideoFrame.from_ndarray(np.zeros((h,w,3), dtype=np.uint8), format='rgb24')
                    for packet in stream.encode(frame): container.mux(packet)
                    for packet in stream.encode(): container.mux(packet)
            return config
        except Exception as exc:
            if codec != 'auto' or candidate == candidates[-1]:
                raise ValueError(f'RGB encoder {candidate} failed: {exc}') from exc
            tqdm.write(f'{candidate} unavailable ({exc}); falling back to CPU H.264')


def resolve_session(path):
    path = path.expanduser()
    if not path.exists() and not path.is_absolute() and len(path.parts) == 1:
        path = SESSIONS_ROOT / path
    if not path.is_dir():
        raise ValueError(f'Session directory not found: {path}')
    return path.resolve()


def _convert_recorded(args):
    started = time.monotonic()
    session = resolve_session(args.session)
    if (session/'CAMERA_CAPTURE_FAILED').exists() or (session/'realsense/capture_failure.json').exists():
        raise ValueError('Session failed camera capture requirements; inspect capture failure report')
    records, report = inspect(session)
    print(json.dumps(report, indent=2))
    if args.inspect: return
    session_metadata = json.loads((session/'session.json').read_text()) if (session/'session.json').exists() else {}
    session_id = session_metadata.get('session_id')
    if session_id is None:
        session_id = session.name
    if not isinstance(session_id, str) or not session_id.removeprefix('session_').strip():
        raise ValueError('session.json session_id must be a nonempty string')
    session_id = session_id.removeprefix('session_')
    operator_id = parse_operator_id(session_metadata.get('operator_id'))
    if not args.task:
        args.task = session_metadata.get('task_description') or session_metadata.get('task')
    if not isinstance(args.task, str) or not args.task.strip():
        raise ValueError('Supply --task when session.json has no task/task_description')
    if args.output is None:
        args.output = session.parent / 'lerobot' / session.name
    if not records: raise ValueError('No usable frames')
    if not report['session_json_present'] and not args.allow_incomplete:
        raise ValueError('Missing session.json: use --allow-incomplete only for diagnostic test exports')
    if len({r['body'] for r in records}) != 1: raise ValueError('Probe rigid body changes within session')
    if args.quality == 'clean':
        clean = session/'quality_control/frame_metadata_clean.csv'
        if not clean.exists(): raise ValueError('Clean quality manifest missing')
        ids = set(indexed(clean)); records = [r for r in records if r['index'] in ids]
    if args.camera_associations:
        replacement = indexed(args.camera_associations)
        for r in records:
            r['cameras'] = replacement.get(r['index'], {})
            if r['cameras'] and int(r['cameras']['frame_synchronized_timestamp_ns']) != r['stamp']:
                raise ValueError('Camera association timestamp differs from source ultrasound mapping')
    if args.camera_invalid == 'drop' and args.cameras != 'off' and report['realsense_bag_present']:
        import yaml
        cams = yaml.safe_load((session/'realsense/factory_calibration.yaml').read_text())['cameras']
        if args.camera: cams = {c:cams[c] for c in args.camera}
        kept = [r for r in records if all(r['cameras'].get(f'{c}_{kind}_association_valid') == '1'
                for c in cams for kind in ('color', 'depth'))]
        report['camera_rejected_source_indices'] = [r['index'] for r in records if not all(
            r['cameras'].get(f'{c}_{kind}_association_valid') == '1' for c in cams for kind in ('color', 'depth'))]
        records = kept
    measured = report['measured_median_fps']
    fps = args.fps or (max(1, int(np.floor(measured))) if measured else 1)
    if measured and fps > measured*1.1 and not args.allow_upsample:
        raise ValueError(f'Requested {fps} Hz exceeds measured {measured:.2f} Hz; choose lower FPS or explicitly --allow-upsample')
    tolerance = args.tolerance_ms if args.tolerance_ms is not None else 500/fps
    max_repeat = args.max_repeat_ms if args.max_repeat_ms is not None else 68.0
    episodes = timeline(records, fps, tolerance, max_repeat)
    if not episodes: raise ValueError('No usable frames on the export grid')
    out = args.output.resolve()
    if out.exists() or out.is_relative_to(session): raise ValueError('Output must be a new directory outside the source session')
    print(f'Export destination: {out}', flush=True)
    for p in args.calibration_file:
        if not p.is_file(): raise ValueError(f'Calibration file missing: {p}')
    from importlib.metadata import version
    if version('lerobot') != '0.6.0': raise ValueError('Requires lerobot[dataset]==0.6.0')
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='openh-camera-', dir=out.parent) as temp:
        cache, shapes, intrinsics = camera_cache(session, episodes, Path(temp)/'images', args.cameras, args.camera, args.camera_invalid, args.cache_workers)
        from pointclouds import PointCloudExporter
        import yaml
        factory = yaml.safe_load((session/'realsense/factory_calibration.yaml').read_text()) if shapes else {}
        cloud_export = PointCloudExporter(session, out, {c:factory['cameras'][c]['depth'].get('frame_id') for c in shapes}, args.pointclouds)
        if args.pointclouds == 'required' and not shapes: raise ValueError('Point clouds require enabled camera export')
        first = read_us(session, episodes[0][0][0]['frame'])
        # Keep lossless PNGs and expose a separate standard video feature for
        # viewers such as LeRobot Annotate. H.264 requires even dimensions.
        us_video_shape = (first.shape[0] + first.shape[0] % 2,
                          first.shape[1] + first.shape[1] % 2, first.shape[2])
        probe_type = args.probe_type or session_metadata.get('probe_type') or 'unknown'
        features = {
            'observation.meta.probe_type': dict(dtype='string', shape=(1,), names=None),
            'observation.meta.session_id': dict(dtype='string', shape=(1,), names=None),
            'observation.meta.operator_id': feature(['id'], 'int64'),
            'observation.images.ultrasound': dict(dtype='image', shape=first.shape, names=['height','width','channel']),
            'observation.images.ultrasound_video': dict(dtype='video', shape=us_video_shape, names=['height','width','channel']),
            'observation.state': feature(POSE + ['gripper']), 'action': feature(POSE + ['gripper']),
            'observation.meta.gripper_present': feature(['present'], 'int64'),
            'observation.meta.host_stamp_ns': feature(['ns'], 'int64'),
            'observation.meta.export_stamp_ns': feature(['ns'], 'int64'),
            'observation.meta.association_stamp_ns': feature(['ns'], 'int64'),
            'observation.meta.clarius_stamp_ns': feature(['ns'], 'int64'),
            'observation.meta.source_frame_index': feature(['index'], 'int64'),
            'observation.meta.resampling_offset_ms': feature(['ms']),
            'observation.meta.action_valid': feature(['valid'], 'int64'),
            # LeRobot 0.6.0 treats any stats key containing 'image' as an image tensor.
            'observation.meta.repeated_frame': feature(['repeated'], 'int64'),
            'observation.meta.gap_filled': feature(['substituted_bundle'], 'int64'),
            'observation.meta.contact': feature(['contact'], 'int64'),
            'observation.meta.force_torque': feature(WRENCH),
            'observation.meta.force_valid': feature(['valid'], 'int64'),
            'observation.meta.contact_force_torque': feature(['fx','fy','fz','tx','ty','tz']),
            'observation.meta.contact_force_valid': feature(['valid'], 'int64'),
            'observation.meta.imu': feature(IMU),
            'observation.meta.imu_valid': feature(['valid'], 'int64'),
            'observation.meta.pixel_spacing_mm': feature(['mm']),
        }
        for cam, shape in shapes.items():
            features[f'observation.images.{cam}'] = dict(dtype='video', shape=shape, names=['height','width','channel'])
            features[f'observation.meta.{cam}_pointcloud_valid'] = feature(['valid'], 'int64')
            features[f'observation.meta.{cam}_pointcloud_index'] = feature(['index'], 'int64')
            for kind in ('color','depth'):
                features[f'observation.meta.{cam}_{kind}_valid'] = feature(['valid'], 'int64')
                features[f'observation.meta.{cam}_{kind}_index'] = feature(['index'], 'int64')
                features[f'observation.meta.{cam}_{kind}_stamp_ns'] = feature(['ns'], 'int64')
        sound_present = any(r['frame'].get('speed_of_sound_m_s', '') != '' for ep in episodes for r,_ in ep)
        if sound_present:
            features['observation.meta.speed_of_sound_m_s'] = feature(['recorded_value'])
            features['observation.meta.speed_of_sound_present'] = feature(['present'], 'int64')
        encoder = rgb_encoder(args.rgb_codec, {**shapes, 'ultrasound_video': us_video_shape}, fps)
        print(f'RGB encoder: {encoder.vcodec if encoder else "none"}; ultrasound: lossless PNG', flush=True)
        # Streaming video statistics can omit singleton episodes; use batch encoding after splits.
        ds = LeRobotDataset.create(repo_id=args.repo_id, root=out, robot_type='freehand_ultrasound_optitrack', fps=fps,
            features=features, use_videos=True, image_writer_threads=args.cache_workers,
            rgb_encoder=encoder, streaming_encoding=len(episodes) == 1, encoder_threads=2, encoder_queue_maxsize=8)
        # LeRobot's singleton and multi-frame statistics have different dtypes.
        # Normalize summary statistics before Arrow combines episode metadata;
        # source timestamps in the actual frame data remain exact int64 values.
        save_episode_metadata = ds.meta.save_episode
        def save_typed_episode_metadata(episode_index, episode_length, episode_tasks,
                                        episode_stats, episode_metadata):
            stats = {key: {name: np.asarray(value, dtype=np.int64 if name == 'count' else np.float64)
                           for name, value in values.items()}
                     for key, values in episode_stats.items()}
            return save_episode_metadata(episode_index, episode_length, episode_tasks, stats, episode_metadata)
        ds.meta.save_episode = save_typed_episode_metadata
        (out/'CONVERSION_INCOMPLETE').write_text('Do not use until conversion finishes successfully.\n')
        manifest = []
        for ep_id, ep in enumerate(tqdm(episodes, desc="Episodes", unit="episode")):
            previous = None
            for j, (r, target) in enumerate(tqdm(ep, desc=f"Episode {ep_id + 1} frames", unit="frame", leave=False)):
                f = r['frame']; force = vector(r['force'], WRENCH)
                if int(r['force'].get('sample_count') or 0) <= 0: force = None
                contact = vector(r['force'], ['contact_'+k for k in WRENCH])
                if int(r['force'].get('contact_sample_count') or 0) <= 0: contact = None
                imu = vector(r['imu'], IMU) if r['imu'].get('imu_valid') == '1' else None
                def scalar(x, dtype='int64'): return np.array([x], dtype=dtype)
                valid_action = action_is_valid(ep, j, fps)
                us_pixels = read_us(session, f)
                us_video_pixels = np.pad(us_pixels, ((0, us_pixels.shape[0] % 2),
                    (0, us_pixels.shape[1] % 2), (0, 0)), mode='edge')
                frame = {'observation.images.ultrasound': us_pixels,
                    'observation.images.ultrasound_video': us_video_pixels,
                    'observation.state': np.r_[r['pose'], np.float32(0)],
                    'action': np.r_[ep[j+1][0]['pose'] if valid_action else r['pose'], np.float32(0)],
                    'observation.meta.gripper_present': scalar(0),
                    'task': args.task,
                    'observation.meta.probe_type': probe_type,
                    'observation.meta.session_id': session_id,
                    'observation.meta.operator_id': scalar(-1 if operator_id is None else operator_id),
                    'observation.meta.host_stamp_ns': scalar(int(f['ros_stamp_sec'])*10**9+int(f['ros_stamp_nanosec'])),
                    'observation.meta.export_stamp_ns': scalar(target),
                    'observation.meta.association_stamp_ns': scalar(r['stamp']),
                    'observation.meta.clarius_stamp_ns': scalar(int(f['clarius_timestamp_ns'])),
                    'observation.meta.source_frame_index': scalar(r['index']),
                    'observation.meta.resampling_offset_ms': scalar((r['stamp']-target)/1e6, 'float32'),
                    'observation.meta.action_valid': scalar(valid_action),
                    'observation.meta.repeated_frame': scalar(previous == r['index']),
                    'observation.meta.gap_filled': scalar(r['gap_filled']),
                    'observation.meta.contact': scalar(r['contact_label']),
                    'observation.meta.force_torque': force if force is not None else np.zeros(6,np.float32),
                    'observation.meta.force_valid': scalar(force is not None),
                    'observation.meta.contact_force_torque': contact if contact is not None else np.zeros(6,np.float32),
                    'observation.meta.contact_force_valid': scalar(contact is not None),
                    'observation.meta.imu': imu if imu is not None else np.zeros(13,np.float32),
                    'observation.meta.imu_valid': scalar(imu is not None),
                    'observation.meta.pixel_spacing_mm': scalar(float(f['pixel_spacing_mm']), 'float32')}
                if sound_present:
                    sound = vector(f, ['speed_of_sound_m_s'])
                    frame['observation.meta.speed_of_sound_m_s'] = sound if sound is not None else np.zeros(1,np.float32)
                    frame['observation.meta.speed_of_sound_present'] = scalar(sound is not None)
                entry = dict(episode_index=ep_id, frame_index=j, source_frame_index=r['index'], source_association_ns=r['stamp'], export_ns=target, gap_filled=r['gap_filled'],
                             repeated_frame=previous == r['index'], source_offset_ms=(r['stamp']-target)/1e6, cameras={})
                for cam in shapes:
                    cr = r['cameras']
                    valid, indices, stamps, paths = {}, {}, {}, {}
                    for kind in ('color','depth'):
                        idx = int(cr.get(f'{cam}_{kind}_index') or -1)
                        path = cache.get((cam,kind,idx))
                        valid[kind] = cr.get(f'{cam}_{kind}_association_valid') == '1' and path is not None
                        indices[kind] = idx if valid[kind] else -1
                        stamps[kind] = int(cr[f'{cam}_{kind}_timestamp_ns']) if valid[kind] else 0
                        paths[kind] = path if valid[kind] else None
                        frame[f'observation.meta.{cam}_{kind}_valid'] = scalar(valid[kind])
                        frame[f'observation.meta.{cam}_{kind}_index'] = scalar(indices[kind])
                        frame[f'observation.meta.{cam}_{kind}_stamp_ns'] = scalar(stamps[kind])
                    ci, di = indices['color'], indices['depth']
                    if valid['color']:
                        with Image.open(paths['color']) as im: frame[f'observation.images.{cam}'] = np.array(im)
                    else:
                        # LeRobot requires a video value per row. This is missing
                        # data, never a real black camera observation: respect mask.
                        frame[f'observation.images.{cam}'] = np.zeros(shapes[cam], dtype=np.uint8)
                    cloud = cloud_export.add(cam, di, ci) if valid['color'] and valid['depth'] else None
                    frame[f'observation.meta.{cam}_pointcloud_valid'] = scalar(cloud is not None)
                    frame[f'observation.meta.{cam}_pointcloud_index'] = scalar(cloud['index'] if cloud else -1)
                    relative = None
                    if valid['depth']:
                        relative = Path('depth')/cam/f'{di:08d}.png'
                        dest = out/relative; dest.parent.mkdir(parents=True, exist_ok=True)
                        if not dest.exists(): shutil.copy2(paths['depth'], dest)
                    entry['cameras'][cam] = dict(color_valid=valid['color'], depth_valid=valid['depth'],
                        depth_path=str(relative) if relative else None, depth_scale_m=0.001, native_depth_geometry=True,
                        color_index=ci, depth_index=di, color_stamp_ns=stamps['color'], depth_stamp_ns=stamps['depth'],
                        pointcloud=cloud, rgb_placeholder=not valid['color'])
                manifest.append(entry); ds.add_frame(frame); previous=r['index']
            ds.save_episode()
        print("Finalizing dataset and archiving metadata...", flush=True)
        ds.finalize()
        # Embedded PNG structs can exceed Arrow's binary offset limit in a single
        # episode-sized row group. Keep reader batches bounded, including long sweeps.
        from repack_parquet import repack_dataset
        repack_dataset(out)
        extras = args.calibration_file + ([args.image_plane_calibration] if args.image_plane_calibration else [])
        pointcloud_count = cloud_export.finalize()
        archive_calibration(session, out, extras, intrinsics)
        write_metadata(session, out, episodes, session_metadata)
        report.update(missing_camera_observations={cam:{kind:sum(not m['cameras'][cam][kind+'_valid'] for m in manifest) for kind in ('color','depth')} for cam in shapes},
            session_id=session_id, operator_id=operator_id, task=args.task,
            pointcloud_mode=args.pointclouds, exported_pointclouds=pointcloud_count,
            missing_frame_pointclouds=cloud_export.missing, camera_invalid_policy=args.camera_invalid,
            camera_associations_override=str(args.camera_associations) if args.camera_associations else None,
            export_fps=fps, episodes=len(episodes), exported_frames=len(manifest),
            ultrasound_storage='lossless PNG embedded in Parquet (RGB pixels from read_us)',
            probe_type=probe_type, probe_type_source='operator argument' if args.probe_type else ('session.json' if session_metadata.get('probe_type') else 'unknown'),
            ultrasound_video_copy='observation.images.ultrasound_video (standard LeRobot video feature; same episode timeline; even-dimension edge padding)',
            rgb_codec=encoder.vcodec if encoder else None, streaming_encoding=len(episodes) == 1,
            cache_workers=args.cache_workers, conversion_seconds=time.monotonic()-started,
            calibrations_applied=False, quality=args.quality, cameras=list(shapes), camera_selection=args.cameras,
            repeated_images=sum(ep[j][0]['index']==ep[j-1][0]['index'] for ep in episodes for j in range(1,len(ep))),
            episode_policy='split input session at unfillable fixed-grid slots', chunking='LeRobot defaults',
            tolerance_ms=tolerance, max_repeat_ms=max_repeat,
            gap_filled_frames=sum(r['gap_filled'] for ep in episodes for r,_ in ep),
            contact_labeling={'policy': CONTACT_POLICY, 'counts': {str(v): sum(r['contact_label']==v for ep in episodes for r,_ in ep) for v in (-1,0,1)}},
            incomplete_test_export=args.allow_incomplete,
            resampling='nearest synchronized observation bundle on a fixed-rate grid; substitutions beyond tolerance up to max_repeat_ms absolute offset are marked gap_filled; unfillable slots split episodes; original timing retained',
            state_frame='OptiTrack world', state_origin='recorded probe rigid-body origin', action='next measured absolute probe rigid-body pose in OptiTrack world, metres and quaternion xyzw, gripper=0 (not applicable); derived target, not a robot command; invalid and final actions hold current pose with action_valid=0',
            missing_sensor_policy='zero placeholders with explicit validity masks; never interpret invalid values as measurements')
        if args.camera_associations:
            timing_path = args.camera_associations.with_suffix('.timing.json')
            if timing_path.exists():
                report['camera_association_timing'] = json.loads(timing_path.read_text())
        report['upstream_commit'] = subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip()
        (out/'meta/conversion_report.json').write_text(json.dumps(report,indent=2))
        (out/'meta/frame_provenance.jsonl').write_text(''.join(json.dumps(m)+'\n' for m in manifest))
        from dataset_readme import write_readme
        write_readme(out)
        (out/'CONVERSION_INCOMPLETE').unlink()
        print(f'Exported {len(manifest)} frames to {out}')
    if args.validate:
        subprocess.run([sys.executable,str(UPSTREAM/'scripts/validation/validate_formatting.py'),str(out),'--verbose'],check=True)


def convert(args):
    """Publish only the standardized, officially validated LeRobot export."""
    session = resolve_session(args.session)
    if (session/'CAMERA_CAPTURE_FAILED').exists() or (session/'realsense/capture_failure.json').exists():
        raise ValueError('Session failed camera capture requirements; inspect capture failure report')
    if getattr(args, 'inspect', False):
        return _convert_recorded(args)
    output = (args.output or session.parent/'LeRobot_us_dataset'/session.name).resolve()
    if output.exists() or output.is_relative_to(session):
        raise ValueError('Output must be a new directory outside the source session; existing datasets and annotations are never overwritten')
    required = ['calibration/transforms.yaml', 'calibration/probe_image_plane_calibration.json',
                'calibration/phantom_alignment.yaml', 'calibration/imu_frames.json',
                'clarius/processed/frame_metadata.csv']
    for relative in required:
        if not (session/relative).is_file():
            raise FileNotFoundError(f'Standardized export requires {session/relative}')
    # Check confirmed sensor geometry before the expensive image conversion.
    from imu_features import configuration
    configuration(session)
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f'.{output.name}-conversion-', dir=output.parent))
    recorded, ready = work/'recorded', work/'ready'
    log_dir = output.parent/'logs'
    log_dir.mkdir(exist_ok=True)
    validation_log = log_dir/f'{output.name}_{work.name.rsplit("-",1)[-1]}_validation.log'
    intermediate_args = argparse.Namespace(**vars(args))
    intermediate_args.output = recorded
    intermediate_args.validate = False
    try:
        _convert_recorded(intermediate_args)
        print('Standardizing native depth, world-frame forces, camera transforms and point clouds...', flush=True)
        from build_native_trial import build
        build(recorded, session, ready, include_pointclouds=args.pointclouds != 'off')
        print('Separating IMU, magnetometer and native orientation...', flush=True)
        from split_imu_features import split
        split(ready, session)
        print(f'Running official Open-H validator; log: {validation_log}', flush=True)
        import os
        env = {**os.environ, 'HF_HOME': str(work/'hf-cache'), 'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1'}
        with validation_log.open('w') as log:
            subprocess.run([sys.executable, str(UPSTREAM/'scripts/validation/validate_formatting.py'),
                            str(ready), '--verbose'], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if output.exists():
            raise FileExistsError(f'Output appeared during conversion; leaving it untouched: {output}')
        ready.rename(output)
    except BaseException:
        print(f'Conversion not published. Intermediate files retained for diagnosis: {work}', file=sys.stderr, flush=True)
        raise
    shutil.rmtree(work)
    print(f'Standardized and officially validated export: {output}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('session', type=Path, help=f'Session directory or session name under {SESSIONS_ROOT}')
    p.add_argument('--inspect', action='store_true')
    p.add_argument('--output', type=Path, help='New export directory (default: <session-parent>/LeRobot_us_dataset/<session-name>)')
    p.add_argument('--task')
    p.add_argument('--probe-type', help='Operator-confirmed probe type; defaults to session.json probe_type, otherwise unknown')
    p.add_argument('--cache-workers', type=int, default=4, help='Parallel lossless camera PNG writers (default: 4)')
    p.add_argument('--rgb-codec', choices=['auto','h264','h264_nvenc','libsvtav1'], default='auto', help='Video copies: auto probes NVIDIA NVENC, falling back to CPU H.264; embedded ultrasound PNGs remain lossless')
    p.add_argument('--repo-id', default='local/freehand-ultrasound')
    p.add_argument('--fps', type=int)
    p.add_argument('--tolerance-ms', type=float)
    p.add_argument('--max-repeat-ms', type=float, help='Maximum absolute offset to the nearest whole bundle outside normal tolerance; default: 68 ms; 0 disables gap filling; unfillable slots split episodes')
    p.add_argument('--image-plane-calibration', type=Path, help='Legacy option: archive this file only; no calibration is applied')
    p.add_argument('--calibration-file', action='append', type=Path, default=[], help='Additional provenance file; copied, not implicitly applied')
    p.add_argument('--quality', choices=['recorded','clean'], default='recorded',
                   help='recorded (default): full acquisition without quality_control filtering, including black images; clean: accepted quality-control frames only. Structural pose/timestamp checks still apply.')
    p.add_argument('--cameras', choices=['auto','required','off'], default='auto')
    p.add_argument('--camera', action='append', choices=['d415','d435'], help='Export only selected cameras; repeat for both')
    p.add_argument('--pointclouds', choices=['auto','required','off'], default='off', help='Precomputed clouds: off by default; auto/required explicitly includes XYZ-only auxiliary NPZ files')
    p.add_argument('--camera-associations', type=Path, help='Explicit derived association CSV; selected associations retained in frame provenance')
    p.add_argument('--camera-invalid', choices=['mask','error','drop'], default='mask', help='Keep non-camera observations and mask missing camera streams (default), fail, or explicitly drop bundles')
    p.add_argument('--allow-incomplete', action='store_true')
    p.add_argument('--allow-uncalibrated', action='store_true', help=argparse.SUPPRESS)  # legacy no-op
    p.add_argument('--allow-upsample', action='store_true')
    p.add_argument('--validate', action='store_true', help='Compatibility flag: final official validation is now always performed')
    args = p.parse_args()
    for name in ('fps','tolerance_ms','cache_workers'):
        value = getattr(args,name)
        if value is not None and value <= 0: p.error(f'{name} must be positive')
    if args.max_repeat_ms is not None and (not np.isfinite(args.max_repeat_ms) or args.max_repeat_ms < 0):
        p.error('max-repeat-ms must be finite and nonnegative')
    try: convert(args)
    except (ValueError, FileNotFoundError) as e: p.exit(2, f'Conversion stopped: {e}\n')

if __name__ == '__main__': main()
