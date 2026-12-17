from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
from optitrack_handeye.launching import select_device


def sdk(usb='3.2', missing=False, model='D415', fhd=True):
    def profile(stream, width, height, fps=30):
        p = Mock()
        p.stream_type.return_value = stream
        p.format.return_value = 'rgb8' if stream == 'color' else 'z16'
        p.fps.return_value = fps
        p.as_video_stream_profile.return_value = p
        p.width.return_value = width
        p.height.return_value = height
        return p
    device = Mock()
    device.get_info.side_effect = lambda key: {'name': f'RealSense {model}', 'serial_number': '123', 'usb_type_descriptor': usb}[key]
    device.supports.return_value = True
    sensor = Mock()
    sensor.get_stream_profiles.return_value = [profile('color', 1920, 1080), profile('depth', 1280, 720)]
    if not fhd:
        sensor.get_stream_profiles.return_value.pop(0)
    if not missing:
        sensor.get_stream_profiles.return_value.append(profile('color', 1280, 720))
    device.query_sensors.return_value = [sensor]
    rs = Mock()
    rs.camera_info = SimpleNamespace(**{k:k for k in ('name','serial_number','usb_type_descriptor')})
    rs.stream = SimpleNamespace(color='color', depth='depth')
    rs.format = SimpleNamespace(rgb8='rgb8', z16='z16')
    rs.context.return_value.query_devices.return_value = [device]
    return rs


def test_d415_fhd_color_preserves_depth():
    with patch.dict('sys.modules', pyrealsense2=sdk()):
        assert select_device('d415') == ('123', {'color':'1920x1080x30', 'depth':'1280x720x30'})


@pytest.mark.parametrize('usb', ['2.1', 'unknown'])
def test_usb_rejected(usb):
    with patch.dict('sys.modules', pyrealsense2=sdk(usb)):
        with pytest.raises(RuntimeError, match='USB'):
            select_device('d415')


def test_no_fallback():
    with patch.dict('sys.modules', pyrealsense2=sdk(fhd=False)):
        with pytest.raises(RuntimeError, match='capture blocked'):
            select_device('d415')


def test_d415_does_not_require_720p_color():
    with patch.dict('sys.modules', pyrealsense2=sdk(missing=True)):
        assert select_device('d415') == ('123', {'color':'1920x1080x30', 'depth':'1280x720x30'})


@pytest.mark.parametrize('model', ['D435', 'D435I', 'D435IF'])
def test_d435_fhd_color_preserves_depth(model):
    with patch.dict('sys.modules', pyrealsense2=sdk(model=model)):
        assert select_device('d435') == ('123', {'color':'1920x1080x30', 'depth':'1280x720x30'})


def test_d435_rejects_missing_fhd_without_fallback():
    with patch.dict('sys.modules', pyrealsense2=sdk(model='D435I', fhd=False)):
        with pytest.raises(RuntimeError, match='Required color 1920x1080 at 30 fps unavailable'):
            select_device('d435')


def test_ir_selects_left_y8_without_rgb_requirement():
    rs = sdk(model='D435I', fhd=False)
    rs.stream.infrared = 'infrared'
    rs.format.y8 = 'y8'
    p = Mock()
    p.stream_type.return_value = 'infrared'
    p.stream_index.return_value = 1
    p.format.return_value = 'y8'
    p.fps.return_value = 30
    p.as_video_stream_profile.return_value = p
    p.width.return_value = 1280
    p.height.return_value = 720
    device = rs.context.return_value.query_devices.return_value[0]
    device.query_sensors.return_value[0].get_stream_profiles.return_value.append(p)
    with patch.dict('sys.modules', pyrealsense2=rs):
        assert select_device('d435', calibration_sensor='ir') == (
            '123', {'infra1':'1280x720x30', 'depth':'1280x720x30'})
        p.stream_index.return_value = 2
        with pytest.raises(RuntimeError, match='Required infra1'):
            select_device('d435', calibration_sensor='ir')


def test_invalid_sensor():
    with pytest.raises(ValueError, match='calibration_sensor'):
        select_device('d435', calibration_sensor='depth')


@pytest.mark.parametrize('sensor,disable,expected', [('ir','true',0), ('ir','false',None), ('rgb','true',None)])
def test_emitter_control_is_scoped_to_ir_launch(sensor,disable,expected):
    from launch import LaunchContext
    from optitrack_handeye.launching import description
    ld=description('d435');context=LaunchContext()
    for action in ld.entities[:-1]:
        action.execute(context)
    context.launch_configurations.update(calibration_sensor=sensor,ir_disable_emitter=disable)
    with patch('optitrack_handeye.launching.select_device',return_value=('123',{'depth':'1280x720x30','infra1':'1280x720x30','color':'1920x1080x30'})), patch('optitrack_handeye.launching.Node',side_effect=lambda **kwargs:kwargs):
        nodes=ld.entities[-1].execute(context)
    camera=nodes[0]['parameters'][0]
    assert camera.get('depth_module.emitter_enabled')==expected
    assert camera['depth_module.infra_profile']=='1280x720x30'
    assert nodes[1]['parameters'][0]['ir_median_kernel']==3


def test_d405_reads_factory_geometry_from_selected_720p_profiles(tmp_path):
    import json
    device_sdk = sdk(model='D405', fhd=False)
    device = device_sdk.context.return_value.query_devices.return_value[0]
    depth, color = device.query_sensors.return_value[0].get_stream_profiles.return_value
    depth.get_extrinsics_to.return_value = SimpleNamespace(
        rotation=[1, 0, 0, 0, 1, 0, 0, 0, 1], translation=[0, 0, 0])
    with patch.dict('sys.modules', pyrealsense2=device_sdk), patch(
            'optitrack_handeye.calibration_sync.workspace_root', return_value=tmp_path):
        assert select_device('d405') == ('123', {'color':'1280x720x30', 'depth':'1280x720x30'})
    depth.get_extrinsics_to.assert_called_once_with(color)
    geometry = json.loads((tmp_path/'calibration/cameras/camera_geometry_123.json').read_text())
    assert geometry['camera_serial'] == '123'
    assert geometry['depth_to_color']['translation_m'] == [0, 0, 0]
