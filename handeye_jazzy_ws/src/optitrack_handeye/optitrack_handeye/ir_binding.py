"""Permanent left-IR optical mount expressed in an OptiTrack camera rigid body."""
import hashlib
import json
from pathlib import Path
import fcntl
import numpy as np
import yaml
from .calibration_sync import atomic_write


def verify_depth_ir_geometry(serial):
    import pyrealsense2 as rs
    devices = [d for d in rs.context().query_devices()
               if d.get_info(rs.camera_info.serial_number) == serial]
    if len(devices) != 1:
        raise ValueError(f'Expected connected camera serial {serial}')
    profiles = [p for s in devices[0].query_sensors() for p in s.get_stream_profiles()]
    depth = next(p for p in profiles if p.stream_type() == rs.stream.depth)
    infrared = next(p for p in profiles if p.stream_type() == rs.stream.infrared and p.stream_index() == 1)
    extrinsics = depth.get_extrinsics_to(infrared)
    if not (np.allclose(extrinsics.rotation, np.eye(3).reshape(-1), atol=1e-8, rtol=0)
            and np.allclose(extrinsics.translation, 0, atol=1e-8, rtol=0)):
        raise ValueError('Expected coincident depth and rectified left-IR optical frames')
    return dict(camera_serial=serial, rotation_column_major=list(extrinsics.rotation),
                translation_m=list(extrinsics.translation))


def make_ir_mount(model, serial, body, raw, reference, evidence):
    from .auto_binding import matrix, packed
    data = yaml.safe_load(raw)
    params = data['parameters']
    if (model not in ('d405', 'd415', 'd435') or params.get('name') != model+'_optitrack_probe2_ir'
            or params.get('calibration_type') != 'eye_on_base'
            or params.get('robot_base_frame') != 'map'
            or params.get('tracking_base_frame') != model+'_infra1_optical_frame'):
        raise ValueError('Incompatible IR hand-eye calibration name/frames')
    transform = data['transform']
    t = np.array([transform['translation'][a] for a in 'xyz'], dtype=float)
    q = np.array([transform['rotation'][a] for a in 'xyzw'], dtype=float)
    if not np.isfinite(np.r_[t, q]).all() or abs(np.linalg.norm(q)-1) > .01:
        raise ValueError('Invalid IR hand-eye transform')
    world_ir = matrix(dict(translation_m=t, quaternion_xyzw=q))
    body_ir = np.linalg.inv(reference) @ world_ir
    checksum = hashlib.sha256(raw).hexdigest()
    binding = dict(evidence, handeye_sha256=checksum,
        reference_world_T_body=packed(reference), reference_world_T_ir=packed(world_ir),
        composition='body_T_infra1 = inverse(reference_world_T_body) @ reference_world_T_infra1',
        matrix_convention='parent_T_child; row-major 4x4; column vectors; metres')
    return dict(camera_serial=serial, rigid_body_name=str(body),
        reference_frame=model+'_depth_optical_frame', source_sensor_frame=model+'_infra1_optical_frame',
        calibration_mode='tracked_camera', rigid_body_T_reference_frame=packed(body_ir),
        source_handeye_file=model+'_optitrack_probe2_ir.calib', source_handeye_sha256=checksum,
        marker_binding=binding)


def save_ir_mount(root, mount, raw, samples):
    """Archive evidence and replace only this serial's IR mount; RGB stays intact."""
    root = Path(root)
    archive = root/'calibration/handeye'
    archive.mkdir(parents=True, exist_ok=True)
    checksum = mount['source_handeye_sha256']
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError('IR calibration changed during binding')
    target = root/'calibration/cameras'/f"camera_ir_mount_{mount['camera_serial']}.json"
    encoded = (json.dumps(mount, indent=2)+'\n').encode()
    with (archive/'sync.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            previous = target.read_bytes()
            atomic_write(archive/f'{target.stem}_before_{hashlib.sha256(previous).hexdigest()}.json', previous)
        prefix = f"{mount['source_handeye_file'][:-6]}_{checksum}"
        atomic_write(archive/(prefix+'.calib'), raw)
        atomic_write(archive/(prefix+'_binding.json'), encoded)
        atomic_write(archive/(prefix+'_poses.json'), (json.dumps(samples, indent=2)+'\n').encode())
        atomic_write(target, encoded)
    return target
