import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
import yaml
from optitrack_handeye.calibration_sync import CONVENTION, sync_saved_calibrations


def fixture_files(tmp_path):
    root = tmp_path/'repo'; source = tmp_path/'saved'; source.mkdir()
    (root/'calibration/cameras').mkdir(parents=True)
    (root/'calibration/cameras/optitrack_camera_mapping.json').write_text(json.dumps({'d415':'11','d435':'10'}))
    geometry = root/'calibration/cameras'; geometry.mkdir(parents=True, exist_ok=True)
    (geometry/'camera_geometry_123.json').write_text(json.dumps({'camera_serial':'123',
        'depth_to_color': {'rotation_column_major':np.eye(3).reshape(-1).tolist(), 'translation_m':[.02,0,0]}}))
    active = root/'calibration/realsense_optitrack_extrinsics.yaml'
    active.write_text(yaml.safe_dump({'convention':CONVENTION, 'schema_version':1,
        'cameras': {'d415':{'camera_serial':'123'}, 'd435':{'keep':'existing calibration'}}}))
    data = {'parameters':{'name':'d415_optitrack_probe2', 'calibration_type':'eye_on_base',
                         'robot_base_frame':'map','tracking_base_frame':'d415_color_optical_frame'},
            'transform':{'translation':{'x':1.,'y':2.,'z':3.},'rotation':{'x':0.,'y':0.,'z':0.,'w':1.}}}
    saved = source/'d415_optitrack_probe2.calib'; saved.write_text(yaml.safe_dump(data))
    return root, source, active, saved, data


def test_sync_latest_and_preserve_other_camera(tmp_path):
    root, source, active, saved, data = fixture_files(tmp_path)
    original = active.read_bytes()
    assert sync_saved_calibrations(root, source) == ['d415']
    result = yaml.safe_load(active.read_text())['cameras']
    np.testing.assert_allclose(result['d415']['world_T_reference_frame']['translation_m'], [1.02,2,3])
    assert result['d435'] == {'keep':'existing calibration'}
    assert result['d415']['source_handeye_sha256'] == hashlib.sha256(saved.read_bytes()).hexdigest()
    assert any(p.read_bytes() == original for p in (root/'calibration/handeye').glob('active_before_*.yaml'))
    assert sync_saved_calibrations(root, source) == []
    data['transform']['translation']['x'] = 4.
    saved.write_text(yaml.safe_dump(data))
    assert sync_saved_calibrations(root, source) == ['d415']
    assert yaml.safe_load(active.read_text())['cameras']['d415']['world_T_reference_frame']['translation_m'][0] == 4.02


def test_invalid_new_save_keeps_active_calibration(tmp_path):
    root, source, active, saved, data = fixture_files(tmp_path)
    original = active.read_bytes()
    data['parameters']['tracking_base_frame'] = 'd435_color_optical_frame'
    saved.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match='incompatible'):
        sync_saved_calibrations(root, source)
    assert active.read_bytes() == original


def test_bound_calibration_cannot_be_overwritten_by_handeye_sync(tmp_path):
    root, source, active, saved, data = fixture_files(tmp_path)
    doc=yaml.safe_load(active.read_text())
    doc['cameras']['d415'].update(calibration_mode='tracked_camera',marker_binding={'reference_session':'stable'},
        source_handeye_sha256=hashlib.sha256(saved.read_bytes()).hexdigest())
    active.write_text(yaml.safe_dump(doc));before=active.read_bytes()
    assert sync_saved_calibrations(root,source)==[]
    assert active.read_bytes()==before
    data['transform']['translation']['x']=10.
    saved.write_text(yaml.safe_dump(data))
    with pytest.warns(UserWarning,match='marker-relative calibration retained'):
        assert sync_saved_calibrations(root,source)==[]
    assert active.read_bytes()==before
    assert len(list((root/'calibration/handeye').glob('d415_pending_*.calib')))==1
