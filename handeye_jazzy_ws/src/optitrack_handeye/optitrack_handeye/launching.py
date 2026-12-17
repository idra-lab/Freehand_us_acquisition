from .ir_processing import validate_ir_filter
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def select_device(model, serial='', calibration_sensor='rgb'):
    if calibration_sensor not in ('rgb', 'ir'):
        raise ValueError("calibration_sensor must be rgb or ir")
    import pyrealsense2 as rs
    # Keep the d435 ROS/calibration identity for the physical D435if, which
    # the SDK can report as D435I.
    sdk_models = ('D435', 'D435I', 'D435IF') if model.lower() == 'd435' else (model.upper(),)
    devices = [d for d in rs.context().query_devices()
               if d.get_info(rs.camera_info.name).upper().split()[-1] in sdk_models
               and (not serial or d.get_info(rs.camera_info.serial_number) == serial.lstrip('_'))]
    if len(devices) != 1:
        raise RuntimeError(f'Expected one {model} (SDK models: {", ".join(sdk_models)}); '
                           f'found {len(devices)}. Connect camera or specify serial_no.')
    d = devices[0]
    usb = d.get_info(rs.camera_info.usb_type_descriptor) if d.supports(rs.camera_info.usb_type_descriptor) else 'unknown'
    if not usb.startswith('3.'):
        raise RuntimeError(f'{model} is USB {usb}; reconnect using a USB 3 cable/port.')
    profiles = {}
    selected = {}
    streams = [('color', rs.stream.color), ('depth', rs.stream.depth)] if calibration_sensor == 'rgb' else [('infra1', rs.stream.infrared), ('depth', rs.stream.depth)]
    for label, stream in streams:
        width, height = (1920, 1080) if label == 'color' and model != 'd405' else (1280, 720)
        ps = [p.as_video_stream_profile() for s in d.query_sensors() for p in s.get_stream_profiles()
              if p.stream_type() == stream and p.fps() == 30
              and p.format() == (rs.format.rgb8 if label == 'color' else rs.format.y8 if label == 'infra1' else rs.format.z16)
              and (label != 'infra1' or p.stream_index() == 1)]
        if not any(p.width() == width and p.height() == height for p in ps):
            raise RuntimeError(f'Required {label} {width}x{height} at 30 fps unavailable; capture blocked.')
        selected[label] = next(p for p in ps if p.width() == width and p.height() == height)
        profiles[label] = f'{width}x{height}x30'
    serial = d.get_info(rs.camera_info.serial_number)
    if model == 'd405' and calibration_sensor == 'rgb':
        import json
        from .calibration_sync import workspace_root, atomic_write
        extr = selected['depth'].get_extrinsics_to(selected['color'])
        geometry = {'camera_serial': serial, 'depth_to_color': {
            'rotation_column_major': list(extr.rotation), 'translation_m': list(extr.translation)}}
        atomic_write(workspace_root()/'calibration/cameras'/f'camera_geometry_{serial}.json',
                     (json.dumps(geometry, indent=2)+'\n').encode())
    print(f'{model}: serial={serial}, USB={usb}, profiles={profiles}', flush=True)
    return serial, profiles

def description(model):
    def start(context):
        value = lambda key: LaunchConfiguration(key).perform(context)
        sensor = value('calibration_sensor')
        if sensor not in ('rgb', 'ir'):
            raise ValueError('calibration_sensor must be rgb or ir')
        kernel = int(value('ir_median_kernel'))
        validate_ir_filter(kernel)
        nodes = []
        serial = ""
        if value('start_camera').lower() == 'true':
            serial, profiles = select_device(model, value('serial_no'), sensor)
            nodes.append(Node(package='realsense2_camera', executable='realsense2_camera_node',
                namespace='realsense', name=model, output='screen', parameters=[{
                    **({'depth_module.emitter_enabled':0} if model != 'd405' and sensor == 'ir' and value('ir_disable_emitter').lower() == 'true' else {}),
                    **({'depth_module.color_profile':profiles.get('color','1280x720x30'),
                        'depth_module.color_format':'RGB8'} if model == 'd405' else {}),
                    'camera_name':model, 'serial_no':'_'+serial, 'enable_color':sensor == 'rgb',
                    'initial_reset':value('camera_initial_reset').lower()=='true',
                    'enable_depth':value('enable_depth').lower()=='true', 'enable_infra1':sensor == 'ir', 'enable_infra2':False,
                    'rgb_camera.color_profile':profiles.get('color', '1920x1080x30'),
                    'depth_module.infra_profile':profiles.get('infra1', '1280x720x30'),
                    'depth_module.infra1_format':'Y8',
                    'depth_module.depth_profile':profiles['depth'],
                    'rgb_camera.color_format':'RGB8','depth_module.depth_format':'Z16',
                    'depth_module.inter_cam_sync_mode':0, 'rgb_camera.enable_auto_exposure':True,
                    'depth_module.enable_auto_exposure':sensor != 'ir', 'publish_tf':True, 'pointcloud.enable':False, 'align_depth.enable':False}]))
        if sensor == 'ir' and value('start_camera').lower() != 'true' and value('ir_disable_emitter').lower() == 'true':
            print('IR: external driver selected; disable its depth_module.emitter_enabled separately. Image filtering remains enabled.', flush=True)
        nodes.append(Node(package='optitrack_handeye', executable='tracking_bridge', name=model+'_tracking',
            output='screen', parameters=[{'model':model,'calibration_sensor':sensor,'ir_median_kernel':kernel,'camera_serial':ParameterValue(serial, value_type=str),'marker_length':float(value('marker_length')),
                'dictionary':value('dictionary'),'marker_id':int(value('marker_id')),'rigid_body_id':ParameterValue(value('rigid_body_id'), value_type=str),
                'image_topic':value('image_topic'),'camera_info_topic':value('camera_info_topic'),
                'aruco_min_marker_distance_rate':float(value('aruco_min_marker_distance_rate')),
                'aruco_thresh_window_max':int(value('aruco_thresh_window_max')),
                'aruco_thresh_window_step':int(value('aruco_thresh_window_step')),
                'aruco_refine_corners':value('aruco_refine_corners').lower()=='true',
                'rigid_bodies_topic':value('rigid_bodies_topic'),'gui':value('gui').lower()=='true',
                'preview':value('preview').lower()=='true'}]))
        return nodes
    defaults = {'calibration_sensor':'rgb','ir_median_kernel':'3','ir_disable_emitter':'true','marker_id':'2','marker_length':'0.13','dictionary':'DICT_4X4_50','rigid_body_id':'12',
        'aruco_min_marker_distance_rate':'0.03','aruco_thresh_window_max':'53','aruco_thresh_window_step':'10','aruco_refine_corners':'true',
        'start_camera':'true','camera_initial_reset':'true','enable_depth':'true','serial_no':'','gui':'true','preview':'true','image_topic':'','camera_info_topic':'','rigid_bodies_topic':''}
    return LaunchDescription([DeclareLaunchArgument(k,default_value=v) for k,v in defaults.items()]+[OpaqueFunction(function=start)])
