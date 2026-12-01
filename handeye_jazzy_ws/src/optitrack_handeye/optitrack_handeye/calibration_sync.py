"""Promote saved per-camera hand-eye results to the shared active calibration."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import warnings
import numpy as np
import yaml
from transforms3d.quaternions import mat2quat, quat2mat

CONVENTION = 'parent_T_child; translation in metres; quaternion xyzw'


def workspace_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / 'calibration/cameras/optitrack_camera_mapping.json').is_file():
            return parent
    raise RuntimeError('Cannot locate dataset acquisition calibration directory')


def atomic_write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name+'.')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def converted_entry(model, raw, geometry, body):
    data = yaml.safe_load(raw)
    p = data['parameters']
    if (p['name'] != model+'_optitrack_probe2' or p['calibration_type'] != 'eye_on_base'
            or p['robot_base_frame'] != 'map'
            or p['tracking_base_frame'] != model+'_color_optical_frame'):
        raise ValueError(f'{model}: incompatible hand-eye calibration frames/name')
    transform = data['transform']
    t = np.array([transform['translation'][a] for a in 'xyz'], dtype=float)
    q = np.array([transform['rotation'][a] for a in 'wxyz'], dtype=float)
    if not np.isfinite(t).all() or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > .01:
        raise ValueError(f'{model}: invalid hand-eye transform')
    factory = geometry['depth_to_color']
    rotation = np.array(factory['rotation_column_major']).reshape(3,3,order='F')
    offset = np.array(factory['translation_m'], dtype=float)
    if (not np.isfinite(rotation).all() or not np.isfinite(offset).all()
            or offset.shape != (3,) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)):
        raise ValueError(f'{model}: invalid factory depth-to-color geometry')
    # SDK depth_to_color maps depth coordinates into the color frame.
    world_rotation = quat2mat(q)
    depth_q = mat2quat(world_rotation @ rotation)
    digest = hashlib.sha256(raw).hexdigest()
    return dict(rigid_body_name=str(body), camera_serial=str(geometry['camera_serial']),
        reference_frame=model+'_depth_optical_frame', parent_frame='map', calibration_mode='fixed_world',
        world_T_reference_frame=dict(translation_m=(t+world_rotation @ offset).tolist(),
                                     quaternion_xyzw=depth_q[[1,2,3,0]].tolist()),
        calibration_method='easy_handeye2_eye_on_base', source_handeye_file=model+'_handeye_applied.calib',
        source_handeye_sha256=digest,
        conversion='map_T_depth = map_T_color @ color_T_depth (factory depth_to_color)',
        scope_note='Fixed world pose: valid only while camera placement and OptiTrack world origin remain unchanged.')


def sync_saved_calibrations(root=None, source_dir=None):
    root = Path(root) if root else workspace_root()
    source_dir = Path(source_dir) if source_dir else Path.home()/'.ros2/easy_handeye2/calibrations'
    archive = root/'calibration/handeye'
    archive.mkdir(parents=True, exist_ok=True)
    updated = []
    # Both launch processes may run simultaneously; serialize read-modify-write.
    with (archive/'sync.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        destination = root/'calibration/realsense_optitrack_extrinsics.yaml'
        old = destination.read_bytes()
        document = yaml.safe_load(old)
        if document.get('convention') != CONVENTION:
            raise ValueError('Unsupported active calibration convention')
        mapping = json.loads((root/'calibration/cameras/optitrack_camera_mapping.json').read_text())
        for model in ('d415', 'd435'):
            # Easy_handeye overwrites this canonical file on each explicit Save.
            source = source_dir/(model+'_optitrack_probe2.calib')
            if not source.is_file():
                continue
            raw = source.read_bytes()
            previous = document['cameras'].get(model, {})
            # A new fixed-world hand-eye result cannot identify a moving mount:
            # it needs a new stationary reference session before promotion.
            if previous.get('marker_binding'):
                digest = hashlib.sha256(raw).hexdigest()
                if digest != previous.get('source_handeye_sha256'):
                    pending = archive/f'{model}_pending_{digest}.calib'
                    if not pending.exists():
                        atomic_write(pending, raw)
                        warnings.warn(f'{model}: new hand-eye result saved as pending; '
                                      'marker-relative calibration retained. Bind it using a new stationary session.')
                continue
            serial = str(previous.get('camera_serial', ''))
            geometry_path = root/'calibration/cameras'/f'camera_geometry_{serial}.json'
            geometry_raw = geometry_path.read_bytes()
            geometry = json.loads(geometry_raw)
            if str(geometry['camera_serial']) != serial:
                raise ValueError(f'{model}: camera geometry serial mismatch')
            entry = converted_entry(model, raw, geometry, mapping[model])
            entry['source_geometry_sha256'] = hashlib.sha256(geometry_raw).hexdigest()
            if all(previous.get(k) == v for k,v in entry.items()):
                continue
            digest = entry['source_handeye_sha256']
            atomic_write(archive/f'{model}_{digest}.calib', raw)
            atomic_write(archive/entry['source_handeye_file'], raw)
            document['cameras'][model] = entry
            updated.append(model)
        if updated:
            atomic_write(archive/('active_before_'+hashlib.sha256(old).hexdigest()+'.yaml'), old)
            atomic_write(destination, yaml.safe_dump(document, sort_keys=False).encode())
    return updated


def main():
    print('Applied saved calibration:', ', '.join(sync_saved_calibrations()) or 'already current / no saved result')


if __name__ == '__main__':
    main()
