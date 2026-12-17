"""Convert per-serial viewer fits to dataset transforms (metres, XYZW)."""
import hashlib
import fcntl
import json
import math
import yaml
import numpy as np
from pathlib import Path

CONVENTION = "parent_T_child; translation in metres; quaternion xyzw"


def pose(translation, quaternion):
    if len(translation) != 3 or len(quaternion) != 4:
        raise ValueError("Invalid transform dimensions")
    t, q = list(map(float, translation)), list(map(float, quaternion))
    if not all(math.isfinite(v) for v in t + q):
        raise ValueError("Non-finite calibration")
    norm = math.sqrt(sum(v*v for v in q))
    if abs(norm - 1) > .01:
        raise ValueError("Non-unit calibration quaternion")
    return t, [v/norm for v in q]


def multiply(a, b):
    x,y,z,w=a; X,Y,Z,W=b
    return [w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X,
            w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z]


def rotate(q, v):
    return multiply(multiply(q, list(v)+[0]), [-q[0],-q[1],-q[2],q[3]])[:3]


def saved_transform_pose(value):
    """Consume the saved composed transform; never refit its calibration inputs.

    Older sessions retain their translation/quaternion representation. New saves
    also carry the full matrix; reject inconsistent representations.
    """
    t, q = pose(value['translation_m'], value['quaternion_xyzw'])
    if 'matrix_4x4' not in value:
        return t, q
    m = np.asarray(value['matrix_4x4'], dtype=float)
    expected = np.eye(4)
    expected[:3, :3] = np.array([rotate(q, axis) for axis in np.eye(3)]).T
    expected[:3, 3] = t
    if (m.shape != (4, 4) or not np.isfinite(m).all()
            or not np.allclose(m, expected, atol=1e-9, rtol=0)):
        raise ValueError('Saved composed matrix differs from its translation/quaternion')
    # Quaternion is the verified ROS representation of this matrix's rotation.
    return m[:3, 3].tolist(), q


def inverse(value):
    t,q=value; qi=[-q[0],-q[1],-q[2],q[3]]
    return rotate(qi, [-v for v in t]), qi


def compose(a, b):
    ta,qa=a; tb,qb=b
    rb=rotate(qa,tb)
    return [ta[i]+rb[i] for i in range(3)], multiply(qa,qb)


def load_mount(directory, serial, model, body_id, optical_frame):
    if not serial or not serial.isalnum():
        raise ValueError(f"Invalid detected camera serial: {serial!r}")
    path=Path(directory)/f"camera_mount_{serial}.json"
    raw=path.read_bytes(); j=json.loads(raw)
    if j.get('schema_version') != 1 or j.get('convention') != 'camera_optical_T_camera_body':
        raise ValueError(f"Unsupported mount calibration: {path}")
    if j.get('camera_serial') != serial:
        raise ValueError(f"Camera serial mismatch: {path}")
    # Viewer stores optical_T_body; downstream dataset uses body_T_optical.
    t,q=inverse(pose(j['translation_m'],j['quaternion_xyzw']))
    entry={'rigid_body_name':str(body_id), 'camera_serial':serial,
           'reference_frame':optical_frame,
           'rigid_body_T_reference_frame':{'translation_m':t,'quaternion_xyzw':q},
           'source_mount_file':path.name, 'source_sha256':hashlib.sha256(raw).hexdigest(),
           'camera_body_at_calibration':j.get('camera_body_at_calibration'),
           'source_optitrack_frame':j.get('source_optitrack_frame'),
           'fit_error_mm':{'rms':j.get('rms_mm'),'max':j.get('max_residual_mm')},
           'calibration_mode':'tracked_camera'}
    if j.get('reference_frame') and j['reference_frame'] != optical_frame:
        raise ValueError(f'Mount optical frame mismatch: {path}')
    if j.get('marker_binding'):
        entry['marker_binding'] = j['marker_binding']
        entry['calibration_method'] = 'handeye_bound_to_camera_markers'
        for key in ('rigid_body_T_reference_frame', 'rigid_body_T_color_optical_frame', 'depth_T_color_optical_frame'):
            if key in j:
                direct = saved_transform_pose(j[key])
                if key == 'rigid_body_T_reference_frame':
                    if (not np.allclose(direct[0], t, atol=1e-9, rtol=0)
                            or abs(abs(sum(a*b for a,b in zip(direct[1],q)))-1)>1e-9):
                        raise ValueError('Saved composed mount differs from inverse optical-to-body transform')
                entry[key] = j[key]
    return entry,raw


def load_session_calibration(directory, mapping_path, devices, optical_frames, active_path=None,
                             handeye_directory=None):
    if handeye_directory is None:
        return _load_session_calibration(directory, mapping_path, devices, optical_frames, active_path)
    if not active_path or not Path(active_path).is_file():
        raise ValueError('Latest easy_handeye calibration requires an active extrinsics file')
    # The calibration launches hold this same lock while promoting both the
    # marker mount and the source snapshot. Never record a partially applied Save.
    lock_path = Path(active_path).parent/'handeye/sync.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        doc, mapping, sources = _load_session_calibration(
            directory, mapping_path, devices, optical_frames, active_path)
        for model, entry in doc['cameras'].items():
            source = Path(handeye_directory)/(model+'_optitrack_probe2.calib')
            if entry.get('calibration_mode') == 'factory_only' and not source.is_file():
                continue
            if not source.is_file():
                raise ValueError(f'{model}: no saved easy_handeye result at {source}; save the calibration first')
            raw = source.read_bytes()
            checksum = hashlib.sha256(raw).hexdigest()
            if checksum != entry.get('source_handeye_sha256'):
                raise ValueError(f'{model}: latest saved easy_handeye result has not been applied to the camera '
                                 'extrinsics; complete Save and automatic camera-marker binding in the '
                                 'calibration launch before recording (refusing stale extrinsics)')
            if entry.get('marker_binding') and entry['marker_binding'].get('handeye_sha256') != checksum:
                raise ValueError(f'{model}: camera-marker binding differs from latest easy_handeye result')
            if sources.get(entry.get('source_handeye_file')) != raw:
                raise ValueError(f'{model}: latest easy_handeye source snapshot missing or inconsistent')
            sources[source.name] = raw
            entry['latest_saved_handeye_file'] = source.name
            entry['latest_saved_handeye_sha256'] = checksum
        return doc, mapping, sources


def _load_session_calibration(directory, mapping_path, devices, optical_frames, active_path=None):
    mapping=json.loads(Path(mapping_path).read_text())
    if mapping.get('schema_version') != 1:
        raise ValueError('Unsupported camera mapping schema')
    if str(mapping.get('d415')) == str(mapping.get('d435')):
        raise ValueError('Duplicate OptiTrack camera IDs')
    if len(set(devices.values())) != len(devices):
        raise ValueError('Duplicate camera serials')
    active = yaml.safe_load(Path(active_path).read_text()) if active_path and Path(active_path).is_file() else {}
    if active and active.get('convention') != CONVENTION:
        raise ValueError('Unsupported active calibration convention')
    entries={};sources={}
    for model,serial in devices.items():
        if not serial or not serial.isalnum():
            raise ValueError(f'Invalid detected camera serial: {serial!r}')
        body=mapping.get('d415' if model == 'd405' else model)
        if body is None or not str(body).isdigit():
            raise ValueError(f'Missing camera rigid-body mapping: {model}')
        fixed = active.get('cameras', {}).get(model, {})
        if (model == 'd405' and not fixed.get('calibration_mode')
                and not (Path(directory)/f'camera_mount_{serial}.json').exists()):
            # Factory calibration relates the imagers; it cannot locate the OptiTrack body.
            entries[model] = dict(camera_serial=serial, rigid_body_name=str(body),
                reference_frame=optical_frames[model], calibration_mode='factory_only')
            if fixed.get('reference_frame') == 'd405_link' and str(fixed.get('rigid_body_name')) == str(body):
                entries[model]['cad_mounting_estimate'] = fixed
            continue
        if fixed.get('calibration_mode') == 'fixed_world':
            if (str(fixed.get('camera_serial')) != serial or fixed.get('parent_frame') != 'map'
                    or fixed.get('reference_frame') != optical_frames[model]):
                raise ValueError(f'{model}: saved hand-eye serial/frame mismatch')
            value = fixed['world_T_reference_frame']
            pose(value['translation_m'], value['quaternion_xyzw'])
            name = fixed['source_handeye_file']
            if Path(name).name != name:
                raise ValueError('Invalid hand-eye source filename')
            raw = (Path(active_path).parent/'handeye'/name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != fixed['source_handeye_sha256']:
                raise ValueError(f'{model}: saved hand-eye checksum mismatch')
            entry = dict(fixed, rigid_body_name=str(body))
            sources[name] = raw
        else:
            entry,raw=load_mount(directory,serial,model,body,optical_frames[model])
            sources[entry['source_mount_file']]=raw
            if fixed.get('marker_binding'):
                if (fixed.get('calibration_mode') != 'tracked_camera'
                        or str(fixed.get('camera_serial')) != serial
                        or fixed.get('reference_frame') != optical_frames[model]
                        or fixed.get('source_sha256') != entry['source_sha256']
                        or not entry.get('marker_binding')):
                    raise ValueError(f'{model}: active marker binding and serial mount disagree')
                value=fixed['rigid_body_T_reference_frame']
                actual=entry['rigid_body_T_reference_frame']
                if value != actual:
                    # Inversion can change the last floating-point bits.
                    a=pose(value['translation_m'],value['quaternion_xyzw'])
                    b=pose(actual['translation_m'],actual['quaternion_xyzw'])
                    if (max(abs(x-y) for x,y in zip(a[0],b[0]))>1e-9
                            or abs(abs(sum(x*y for x,y in zip(a[1],b[1])))-1)>1e-9):
                        raise ValueError(f'{model}: active marker transform and mount disagree')
                entry=dict(fixed,rigid_body_name=str(body))
                name=fixed['source_handeye_file']
                if Path(name).name != name: raise ValueError('Invalid hand-eye source filename')
                handeye=(Path(active_path).parent/'handeye'/name).read_bytes()
                if hashlib.sha256(handeye).hexdigest()!=fixed['source_handeye_sha256']:
                    raise ValueError(f'{model}: marker binding hand-eye checksum mismatch')
                sources[name]=handeye
        for key in ('world_T_reference_frame', 'rigid_body_T_reference_frame',
                    'rigid_body_T_color_optical_frame', 'depth_T_color_optical_frame'):
            if key in entry:
                saved_transform_pose(entry[key])
        entries[model]=entry
    return {'schema_version':1,'convention':CONVENTION,'cameras':entries},mapping,sources


def add_optional_ir_calibrations(document, sources, source_dir, report=lambda message: None, mount_directory=None):
    """Snapshot optional left-IR hand-eye world poses; never gate RGB acquisition.

    D415/D435 depth and left rectified IR optical coordinates coincide (the
    upstream RealSense URDF defines zero depth-to-infra1 offset and identical
    optical rotations). Right IR and arbitrary camera frames are not accepted.
    These are fixed-world results, not camera-marker mounts: moving the camera
    or changing the OptiTrack origin requires a fresh IR calibration.
    """
    if source_dir is None:
        return
    for model, entry in document['cameras'].items():
        try:
            path = Path(source_dir)/(model+'_optitrack_probe2_ir.calib')
            if not path.is_file():
                continue
            raw = path.read_bytes()
            data = yaml.safe_load(raw)
            params = data['parameters']
            if (model not in ('d405', 'd415', 'd435') or params['name'] != path.stem
                    or params['calibration_type'] != 'eye_on_base'
                    or params['robot_base_frame'] != 'map'
                    or params['tracking_base_frame'] != model+'_infra1_optical_frame'
                    or entry['reference_frame'] != model+'_depth_optical_frame'):
                raise ValueError('unsupported IR calibration name/frames')
            value = data['transform']
            t, q = pose([value['translation'][a] for a in 'xyz'],
                        [value['rotation'][a] for a in 'xyzw'])
            checksum = hashlib.sha256(raw).hexdigest()
            optional = dict(camera_serial=entry['camera_serial'],
                reference_frame=entry['reference_frame'], parent_frame='map',
                calibration_mode='fixed_world',
                world_T_reference_frame=dict(translation_m=t, quaternion_xyzw=q),
                source_handeye_file=path.name, source_handeye_sha256=checksum,
                source_sensor_frame=params['tracking_base_frame'],
                conversion='D400 left rectified IR and depth share the optical coordinate system',
                scope_note='Valid only with the same physical camera, camera placement and OptiTrack world origin as IR calibration; source file has no serial identity.')
            mount_path = Path(mount_directory)/f"camera_ir_mount_{entry['camera_serial']}.json" if mount_directory else None
            if mount_path and mount_path.is_file():
                mount_raw = mount_path.read_bytes()
                bound = json.loads(mount_raw)
                if bound.get('source_handeye_sha256') == checksum:
                    if (bound.get('camera_serial') != entry['camera_serial']
                            or bound.get('rigid_body_name') != entry['rigid_body_name']
                            or bound.get('reference_frame') != entry['reference_frame']
                            or bound.get('source_sensor_frame') != params['tracking_base_frame']
                            or bound.get('calibration_mode') != 'tracked_camera'
                            or bound.get('marker_binding', {}).get('handeye_sha256') != checksum):
                        raise ValueError('IR mount identity/frames/source mismatch')
                    saved_transform_pose(bound['rigid_body_T_reference_frame'])
                    optional = dict(bound, source_mount_file=mount_path.name,
                                    source_mount_sha256=hashlib.sha256(mount_raw).hexdigest())
                    sources[mount_path.name] = mount_raw
            sources[path.name] = raw
            entry['optional_ir_calibration'] = optional
            report(f"{model}: optional IR calibration snapshotted ({optional['calibration_mode']})")
        except Exception as error:
            report(f'{model}: optional IR calibration skipped: {error}')
