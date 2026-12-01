import hashlib
import json
import time
import numpy as np
import pytest
import yaml
from optitrack_handeye.auto_binding import CameraBinding, matrix, packed
from test_calibration_sync import fixture_files


def prepare(tmp_path):
    root, source, active, saved, data = fixture_files(tmp_path)
    data['parameters']['tracking_marker_frame'] = 'd415_aruco_2'
    saved.write_text(yaml.safe_dump(data))
    binding = CameraBinding('d415', '123', '12', 'd415_aruco_2', root, source)
    binding.begin()
    for _ in range(110):
        binding.observe('map', [1, 1, 1], [0, 0, 0, 1])
    return binding, active, saved, data


def collect(b, position=(1, 1, 1), quaternion=(0, 0, 0, 1), count=200):
    for _ in range(count):
        b.observe('map', position, quaternion)


def new_save(saved, data):
    data['transform']['translation']['x'] = 2.
    saved.write_text(yaml.safe_dump(data))


def test_new_save_binds_selected_camera_only(tmp_path):
    b, active, saved, data = prepare(tmp_path)
    assert b.apply_saved() is False
    new_save(saved, data)
    assert not b.apply_saved()
    collect(b)
    assert b.apply_saved()
    doc = yaml.safe_load(active.read_text())['cameras']
    assert doc['d435'] == {'keep': 'existing calibration'}
    entry = doc['d415']
    assert entry['camera_serial'] == '123'
    assert entry['rigid_body_name'] == '11'
    assert entry['marker_binding']['calibration_target_body'] == '12'
    assert entry['source_handeye_sha256'] == hashlib.sha256(saved.read_bytes()).hexdigest()
    np.testing.assert_allclose(entry['rigid_body_T_reference_frame']['translation_m'], [1.02, 1, 2])
    mount = json.loads((b.root/'calibration/cameras/camera_mount_123.json').read_text())
    np.testing.assert_allclose(matrix(mount) @ matrix(entry['rigid_body_T_reference_frame']), np.eye(4), atol=1e-10)
    assert not b.apply_saved()


@pytest.mark.parametrize('failure', ['unstable', 'stale', 'wrong_marker', 'wrong_serial', 'unverified'])
def test_invalid_binding_preserves_active(tmp_path, failure):
    b, active, saved, data = prepare(tmp_path)
    before = active.read_bytes()
    new_save(saved, data)
    assert not b.apply_saved()
    collect(b)
    if failure == 'unstable':
        b.samples = b.samples[:140]
        collect(b, [1.01, 1, 1], count=60)
    if failure == 'stale': b.last_seen = time.monotonic()-3
    if failure == 'wrong_marker': b.marker_frame = 'd415_aruco_6'
    if failure == 'wrong_serial':
        p = b.root/'calibration/cameras/camera_geometry_123.json'
        g = json.loads(p.read_text());g['camera_serial'] = '456';p.write_text(json.dumps(g))
    if failure == 'unverified': b.serial = ''
    with pytest.raises(ValueError): b.apply_saved()
    assert active.read_bytes() == before


@pytest.mark.parametrize('model,body', [('d415', '11'), ('d435', '10')])
@pytest.mark.parametrize('factory_offset', [.02, .15])
def test_rgb_mount_from_handeye_follows_moving_camera_without_ir_fit(tmp_path, model, body, factory_offset):
    root, source, active, old_saved, data = fixture_files(tmp_path)
    data['parameters'].update(name=model+'_optitrack_probe2',
        tracking_base_frame=model+'_color_optical_frame', tracking_marker_frame=model+'_aruco_2')
    saved = source/(model+'_optitrack_probe2.calib')
    saved.write_text(yaml.safe_dump(data))
    geometry_path = root/'calibration/cameras/camera_geometry_123.json'
    geometry = json.loads(geometry_path.read_text())
    geometry['depth_to_color']['translation_m'] = [factory_offset, .01, -.03]
    geometry_path.write_text(json.dumps(geometry))
    # No old mount or IR-fit file exists: only factory depth/color geometry.
    b = CameraBinding(model, '123', '12', model+'_aruco_2', root, source)
    b.begin()
    world_body = matrix(dict(translation_m=[1., -2., .5], quaternion_xyzw=[0, 0, .6, .8]))
    expected_body_color = matrix(dict(translation_m=[.03, -.02, .01], quaternion_xyzw=[.6, 0, 0, .8]))
    world_color = packed(world_body @ expected_body_color)
    for _ in range(110):
        b.observe('map', [1., -2., .5], [0, 0, .6, .8])
    data['transform'] = dict(translation=dict(zip('xyz', world_color['translation_m'])),
                            rotation=dict(zip('xyzw', world_color['quaternion_xyzw'])))
    saved.write_text(yaml.safe_dump(data))
    assert not b.apply_saved()
    collect(b, [1., -2., .5], [0, 0, .6, .8])
    assert b.apply_saved()
    entry = yaml.safe_load(active.read_text())['cameras'][model]
    assert entry['rigid_body_name'] == body
    assert entry['calibration_mode'] == 'tracked_camera'
    actual = matrix(entry['rigid_body_T_color_optical_frame'])
    inputs = entry['marker_binding']
    np.testing.assert_allclose(inputs['reference_world_T_body']['matrix_4x4'], world_body, atol=1e-12)
    np.testing.assert_allclose(inputs['reference_world_T_color']['matrix_4x4'],
                               world_body @ expected_body_color, atol=1e-12)
    np.testing.assert_allclose(entry['rigid_body_T_color_optical_frame']['matrix_4x4'],
                               expected_body_color, atol=1e-12)
    np.testing.assert_allclose(entry['rigid_body_T_reference_frame']['matrix_4x4'],
                               matrix(entry['rigid_body_T_reference_frame']), atol=1e-12)
    mount = json.loads((root/'calibration/cameras/camera_mount_123.json').read_text())
    assert mount['marker_binding'] == inputs
    assert mount['rigid_body_T_color_optical_frame'] == entry['rigid_body_T_color_optical_frame']
    assert mount['rigid_body_T_reference_frame'] == entry['rigid_body_T_reference_frame']
    np.testing.assert_allclose(actual, expected_body_color, atol=1e-12)
    np.testing.assert_allclose(matrix(entry['rigid_body_T_reference_frame']) @
        matrix(entry['depth_T_color_optical_frame']), actual, atol=1e-12)
    # Moving and rotating the camera uses the same saved mount, without refitting.
    moved_body = matrix(dict(translation_m=[-3., 2., 1.], quaternion_xyzw=[0, .8, 0, .6]))
    moved_color = moved_body @ actual
    np.testing.assert_allclose(np.linalg.inv(moved_body) @ moved_color, expected_body_color, atol=1e-12)
    assert not np.allclose(moved_color, world_body @ actual)


def test_spike_does_not_poison_save(tmp_path):
    b, active, saved, data = prepare(tmp_path)
    new_save(saved, data)
    assert not b.apply_saved()
    collect(b, count=199)
    b.observe('map', [10, 1, 1], [1, 0, 0, 0])
    assert b.apply_saved()
    entry = yaml.safe_load(active.read_text())['cameras']['d415']
    np.testing.assert_allclose(entry['marker_binding']['reference_world_T_body']['translation_m'], [1, 1, 1])
    assert entry['marker_binding']['rejected_samples'] == 1


def test_tracking_gap_recovers_with_fresh_current_pose(tmp_path):
    b, active, saved, data = prepare(tmp_path)
    new_save(saved, data)
    assert not b.apply_saved()
    collect(b, count=110)
    b.last_seen = time.monotonic()-3
    collect(b, [2, 1, 1])
    assert b.apply_saved()
    entry = yaml.safe_load(active.read_text())['cameras']['d415']
    np.testing.assert_allclose(entry['marker_binding']['reference_world_T_body']['translation_m'], [2, 1, 1])


def test_only_200_post_save_samples_are_used(tmp_path):
    b, active, saved, data = prepare(tmp_path)
    before = active.read_bytes()
    collect(b, [99, 99, 99])
    assert b.samples == []
    new_save(saved, data)
    assert not b.apply_saved()
    collect(b, [2, 1, 1], count=199)
    assert not b.apply_saved()
    assert active.read_bytes() == before
    collect(b, [2, 1, 1], count=1)
    collect(b, [99, 99, 99])  # Freeze the completed batch until application.
    assert b.apply_saved()
    entry = yaml.safe_load(active.read_text())['cameras']['d415']
    assert entry['marker_binding']['samples'] == 200
    np.testing.assert_allclose(entry['marker_binding']['reference_world_T_body']['translation_m'], [2, 1, 1])


def test_second_save_restarts_collection_even_with_identical_contents(tmp_path):
    import os
    b, active, saved, data = prepare(tmp_path)
    new_save(saved, data)
    assert not b.apply_saved()
    collect(b, count=150)
    stat = saved.stat()
    os.utime(saved, ns=(stat.st_atime_ns, stat.st_mtime_ns+1000000))
    assert not b.apply_saved()
    assert b.samples == []
    collect(b, [2, 1, 1])
    assert b.apply_saved()
    stat = saved.stat()
    os.utime(saved, ns=(stat.st_atime_ns, stat.st_mtime_ns+1000000))
    assert not b.apply_saved()
    assert b.samples == []
    collect(b, [3, 1, 1])
    assert b.apply_saved()


@pytest.mark.parametrize('model,body', [('d415','11'),('d435','10')])
def test_ir_save_binds_markers_and_preserves_rgb(tmp_path, monkeypatch, model, body):
    from optitrack_handeye import ir_binding
    root, source, active, old_saved, data = fixture_files(tmp_path)
    data['parameters'].update(name=model+'_optitrack_probe2_ir',
        tracking_base_frame=model+'_infra1_optical_frame',tracking_marker_frame=model+'_aruco_2_ir')
    saved=source/(model+'_optitrack_probe2_ir.calib')
    saved.write_text(yaml.safe_dump(data))
    b=CameraBinding(model,'123','12',model+'_aruco_2_ir',root,source,sensor='ir')
    b.begin(); before=active.read_bytes()
    monkeypatch.setattr(ir_binding,'verify_depth_ir_geometry',lambda serial: dict(camera_serial=serial))
    reference=matrix(dict(translation_m=[1,-2,.5],quaternion_xyzw=[0,0,.6,.8]))
    expected=matrix(dict(translation_m=[.04,-.01,.03],quaternion_xyzw=[.6,0,0,.8]))
    world=packed(reference@expected)
    data['transform']=dict(translation=dict(zip('xyz',world['translation_m'])),
        rotation=dict(zip('xyzw',world['quaternion_xyzw'])))
    saved.write_text(yaml.safe_dump(data))
    assert not b.apply_saved()
    collect(b,[1,-2,.5],[0,0,.6,.8])
    assert b.apply_saved()
    mount=json.loads((root/'calibration/cameras/camera_ir_mount_123.json').read_text())
    assert mount['rigid_body_name']==body and mount['calibration_mode']=='tracked_camera'
    assert mount['source_handeye_sha256']==hashlib.sha256(saved.read_bytes()).hexdigest()
    np.testing.assert_allclose(matrix(mount['rigid_body_T_reference_frame']),expected,atol=1e-12)
    moved=matrix(dict(translation_m=[-3,2,1],quaternion_xyzw=[0,.8,0,.6]))
    np.testing.assert_allclose(moved@matrix(mount['rigid_body_T_reference_frame']),moved@expected,atol=1e-12)
    assert active.read_bytes()==before and not (root/'calibration/cameras/camera_mount_123.json').exists()
    assert not b.apply_saved()


def test_invalid_ir_frames_rejected():
    from optitrack_handeye.ir_binding import make_ir_mount
    data=dict(parameters=dict(name='d415_optitrack_probe2_ir',calibration_type='eye_on_base',
        robot_base_frame='map',tracking_base_frame='d415_infra2_optical_frame'))
    with pytest.raises(ValueError):
        make_ir_mount('d415','123','11',yaml.safe_dump(data).encode(),np.eye(4),{})
