import math
import json
import os
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, Shutdown
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import IfElseSubstitution, PythonExpression
from launch_ros.actions import Node
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

def _project_root():
    """Find project assets from either a source or installed launch file."""
    override = os.environ.get("FREEHAND_US_ROOT")
    candidates = ([Path(override).expanduser().resolve()] if override else [])
    candidates += list(Path(__file__).resolve().parents)
    candidates += list(Path(get_package_share_directory("clarius_ros2")).resolve().parents)
    for candidate in candidates:
        if (candidate / "offline_viewer/config/phantom_alignment.yaml").is_file() and (candidate / "calibration/realsense_optitrack_extrinsics.yaml").is_file():
            return candidate
    raise RuntimeError("Cannot find project calibration assets; set FREEHAND_US_ROOT to the repository root.")


#load bota calibration yaml
def _load_bota_payload_calibration(path):
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError(f"Cannot read BOTA payload calibration {path}: {exc}") from exc

    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise RuntimeError(
            f"Unsupported BOTA payload calibration schema in {path}; expected schema_version: 1"
        )
    #check if quality is OK
    quality = data.get("quality")
    if data.get("model_source") != "user_supplied_geometry" and (not isinstance(quality, dict) or quality.get("status") != "OK"):
        status = quality.get("status", "missing") if isinstance(quality, dict) else "missing"
        raise RuntimeError(
            f"BOTA payload calibration {path} is not accepted (quality.status={status})"
        )

    def finite_number(key):
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RuntimeError(f"BOTA payload calibration {path}: {key} must be numeric")
        value = float(value)
        if not math.isfinite(value):
            raise RuntimeError(f"BOTA payload calibration {path}: {key} must be finite")
        return value

    def vector3(key):
        value = data.get(key)
        if not isinstance(value, list) or len(value) != 3:
            raise RuntimeError(f"BOTA payload calibration {path}: {key} must have 3 values")
        result = []
        for element in value:
            if isinstance(element, bool) or not isinstance(element, (int, float)):
                raise RuntimeError(
                    f"BOTA payload calibration {path}: {key} must contain only numbers"
                )
            element = float(element)
            if not math.isfinite(element):
                raise RuntimeError(
                    f"BOTA payload calibration {path}: {key} must contain finite values"
                )
            result.append(element)
        return result

    mass = finite_number("mass_kg")
    if mass <= 0.0:
        raise RuntimeError(f"BOTA payload calibration {path}: mass_kg must be positive")
    if finite_number("wrench_sign") != 1.0:
        raise RuntimeError(
            f"BOTA payload calibration {path}: Dialga currently requires wrench_sign: 1"
        )

    wrench_map = data.get("raw_wrench_to_model_matrix")
    identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    if not isinstance(wrench_map, list) or len(wrench_map) != 3:
        raise RuntimeError(
            f"BOTA payload calibration {path}: raw_wrench_to_model_matrix must be 3x3"
        )
    try:
        is_identity = all(
            math.isclose(float(wrench_map[row][column]), identity[row][column], abs_tol=1e-12)
            for row in range(3)
            for column in range(3)
        )
    except (IndexError, TypeError, ValueError):
        is_identity = False
    if not is_identity:
        raise RuntimeError(
            f"BOTA payload calibration {path}: Dialga currently requires an identity "
            "raw_wrench_to_model_matrix"
        )

    return {
        "payload_mass_kg": mass,
        "payload_com_in_force_sensor_frame_m": vector3("com_sensor_m"),
        "force_bias_n": vector3("force_bias_N"),
        "torque_bias_nm": vector3("torque_bias_Nm"),
        "force_gravity_response_n_per_mps2": [
            mass, 0.0, 0.0,
            0.0, mass, 0.0,
            0.0, 0.0, mass,
        ], #diag
    }

def generate_launch_description():
    project_root = _project_root()
    capture_contract = json.loads(Path(os.environ.get("REALSENSE_CAPTURE_CONFIG", str(Path(get_package_share_directory("realsense_dual_camera")) / "config/capture_contract.json"))).read_text())

    ld = LaunchDescription()
    #search for the calibration yaml file in the folder
    bota_payload_calibration_path = (
        Path(get_package_share_directory("clarius_ros2"))
        / "config"
        / "bota_active_payload.yaml"
    )
    bota_payload = _load_bota_payload_calibration(bota_payload_calibration_path)

    start_clarius = LaunchConfiguration("start_clarius")
    use_gui = LaunchConfiguration("use_gui") #headless
    mono = LaunchConfiguration("mono") #rgba or grayscale
    caster_pure = LaunchConfiguration("caster_pure")
    integrated_rgba = LaunchConfiguration("integrated_rgba")
    max_frame_rate_hz = LaunchConfiguration("max_frame_rate_hz")
    speed_of_sound_m_s = LaunchConfiguration("speed_of_sound_m_s")
    dataset_output_root = LaunchConfiguration("dataset_output_root")
    start_bota = LaunchConfiguration("start_bota")
    force_startup_tare = LaunchConfiguration("force_startup_tare")
    force_sensor_topic = LaunchConfiguration("force_sensor_topic")
    mocap_rigid_bodies_topic = LaunchConfiguration("mocap_rigid_bodies_topic")
    camera_mode = LaunchConfiguration("camera_mode")
    camera_namespace = LaunchConfiguration("camera_namespace")

    declared_extended_fov = LaunchConfiguration("declared_extended_fov")
    declared_focus_depth_mm = LaunchConfiguration("declared_focus_depth_mm")
    declared_overall_gain_percent = LaunchConfiguration(
        "declared_overall_gain_percent")
    declared_imaging_frequency_mhz = LaunchConfiguration(
        "declared_imaging_frequency_mhz")
    probe_rigid_body_name = LaunchConfiguration("probe_rigid_body_name")
    robot_base_rigid_body_name = LaunchConfiguration("robot_base_rigid_body_name")
    phantom_rigid_body_name = LaunchConfiguration("phantom_rigid_body_name")
    us_mocap_time_offset_ms = LaunchConfiguration("us_mocap_time_offset_ms")
    clock_mapping_lower_quantile = LaunchConfiguration(
        "clock_mapping_lower_quantile")
    transforms_config_path = LaunchConfiguration("transforms_config_path")
    offline_viewer_alignment_config = LaunchConfiguration(
        "offline_viewer_alignment_config")
    #check if this file exists
    #define the geomtric transomfation
    default_transforms_config = PathJoinSubstitution(
        [FindPackageShare("clarius_ros2"), "config", "transforms.yaml"]
    )
    ld.add_action(DeclareLaunchArgument("l7", default_value="false", choices=["true", "false"],
                                        description="Use the L7 probe geometry and marker fit."))
    l7 = LaunchConfiguration("l7")
    #correct small errors, align phantom to virutal pahtnom with the offset on the markers applied
    ld.add_action(
        DeclareLaunchArgument(
            "offline_viewer_alignment_config",
            default_value=IfElseSubstitution(l7, str(project_root / "offline_viewer/config/phantom_alignment_l7.yaml"),
                                             str(project_root / "offline_viewer/config/phantom_alignment.yaml")),
            description=(
                "Active saved fit used for tip/CAD geometry and copied into every "
                "session at Start recording."
            ),
        )
    )
    ld.add_action(DeclareLaunchArgument(
        "start_clarius", default_value="true",
        description="Enable Clarius acquisition; false records other sensors without the Clarius app.",
    ))
    # Argument of clarius_wrapper.
    ld.add_action(
        DeclareLaunchArgument(
            "speed_of_sound_m_s",
            default_value="0.0",
            description=(
                "Explicit Cast research speedOfSound in m/s; 0 leaves the preset unchanged."
            ),
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "integrated_rgba",
            default_value="false",
            description=(
                "Use the optimized lossless RGBA Cast pipeline. Cast remains "
                "separate from the GUI to avoid OpenGL context conflicts."
            ),
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "caster_pure",
            default_value="false",
            description=(
                "Run a minimal Cast callback counter: no ROS image publication, "
                "viewer, recorder, contact detector, or image copies."
            ),
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "max_frame_rate_hz",
            default_value="30.0",
            description="Clarius research maxFrameRate limit in Hz (0 removes the limit).",
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "mono",
            default_value="false",
            description="Request Uncompressed8Bit mono8 directly from the Clarius SDK.",
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "use_gui",
            default_value="true",
            description="Start the ImGui ultrasound viewer.",
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "dataset_output_root",
            default_value=str(project_root.parent / "output"),
            description="Root folder where dataset sessions are saved.",
        )
    )
    ld.add_action(DeclareLaunchArgument(
        "operator_id", default_value="-1",
        description="Numeric operator ID. Use -1 when the operator is unknown.",
    ))
    ld.add_action(
        DeclareLaunchArgument(
            "camera_mode",
            default_value="off",
            choices=["off", "preview", "record"],
            description=(
                "off: do not start RealSense; preview: stream both cameras; "
                "record: stream and save raw camera topics with each Clarius session."
            ),
        )
    )
    for name, default, description in (
        ("camera_namespace", "realsense", "Namespace shared by both RealSense nodes."),
        ("d405", "false", "Use D405 on the first camera slot (OptiTrack body 11)."),
        ("d405_serial_no", "", "D405 serial, empty to discover by model."),
        ("d415_serial_no", "217122061604", "D415 camera serial number (not ASIC serial)."),
        ("d435_serial_no", "250122073492", "D435if camera serial number (not ASIC serial); empty discovers one device."),
        ("d415_depth_profile", "x".join(map(str,capture_contract["cameras"]["d415"]["depth"])), "D415 depth stream profile."),
        ("d415_color_profile", "x".join(map(str,capture_contract["cameras"]["d415"]["color"])), "D415 color stream profile."),
        ("d435_depth_profile", "x".join(map(str,capture_contract["cameras"]["d435"]["depth"])), "D435 depth stream profile."),
        ("d435_color_profile", "x".join(map(str,capture_contract["cameras"]["d435"]["color"])), "D435 color stream profile."),
        ("d415_inter_cam_sync_mode", str(capture_contract["cameras"]["d415"]["sensor"]["inter_cam_sync_mode"]), "D415 hardware sync mode."),
        ("d435_inter_cam_sync_mode", str(capture_contract["cameras"]["d435"]["sensor"]["inter_cam_sync_mode"]), "D435 hardware sync mode."),
        ("fixed_fps", "false", "Save a derived 20 fps timeline with marked frame copies; retain every original frame."),
        ("camera_auto_pointclouds", "true", "Generate losslessly compressed NPZ clouds for every depth frame after camera recordings close."),
        ("camera_association_tolerance_ms", "25.0", "Maximum valid camera-to-US time difference."),
        ("camera_storage_preset", "fastwrite", "MCAP storage preset: zstd_fast for lossless compression, fastwrite for uncompressed recording."),
        (
            "camera_handeye_calibration_directory",
            str(Path.home()/".ros2/easy_handeye2/calibrations"),
            "Latest saved easy_handeye results required and snapshotted at each recording start.",
        ),
        (
            "camera_extrinsics_config",
            str(project_root / "calibration/realsense_optitrack_extrinsics.yaml"),
            "Calibrated OptiTrack rigid-body-to-camera transforms copied into each session.",
        ),
    ):
        ld.add_action(
            DeclareLaunchArgument(name, default_value=default, description=description)
        )
    for name, default, description in (
        ("enable_d415", "true", "Start the D415."),
        ("enable_d435", "true", "Start the D435if in the compatible d435 namespace."),
        ("camera_enable_infra1", str(capture_contract["enable_infra1"]).lower(), "Enable left IR for recorded-session tool tracking."),
        ("camera_align_depth", "false", "Publish depth resampled into color."),
        ("camera_pointcloud", "false", "Publish point clouds online (not recommended while recording)."),
        ("camera_initial_reset", "false", "Reset each RealSense before opening it."),
    ):
        ld.add_action(
            DeclareLaunchArgument(
                name, default_value=default, choices=["true", "false"],
                description=description,
            )
        )
    for name, default, description in (
        ("declared_extended_fov", "",
         "Extended/trapezoidal field of view: on or off. Not readable from "
         "the SDK, and not implied by the frame metadata."),
        ("declared_probe_model", IfElseSubstitution(l7, "l7hd3", "palhd3_linear"),
         "Operator-declared commercial probe model; not detected by SDK."),
        ("declared_focus_depth_mm", "-1.0",
         "Focus depth in mm; -1 leaves it unknown."),
        ("declared_overall_gain_percent", "-1.0",
         "Overall gain in percent; -1 leaves it unknown."),
        ("declared_imaging_frequency_mhz", "-1.0",
         "Imaging frequency in MHz; -1 leaves it unknown."),
    ):
        ld.add_action(
            DeclareLaunchArgument(name, default_value=default,
                                  description=description))
    ld.add_action(
        DeclareLaunchArgument(
            "start_bota",
            default_value="true",
            description=(
                "Declare whether a separately started BOTA sensor is present. "
                "This launch never starts the EtherCAT driver."
            ),
        )
    )
    ld.add_action(DeclareLaunchArgument(
        "force_startup_tare_samples", default_value="200",
        description="Minimum tare samples after settling (200 at 100 Hz = 2 seconds)"))
    ld.add_action(
        DeclareLaunchArgument(
            "force_startup_tare",
            default_value="false",
            description=(
                "Call BOTA reset_wrench with zero desired wrench, then save post-reset bias before opening the viewer while preserving the "
                "calibrated payload gravity. False reuses the robot-calibrated bias."
            ),
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "force_sensor_topic",
            default_value="/bus0/ft_sensor0/ft_sensor_readings/wrench",
            description="WrenchStamped topic saved with Clarius datasets.",
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "mocap_rigid_bodies_topic",
            default_value="/rigid_bodies",
            description="mocap4r2 RigidBodies topic saved with Clarius datasets.",
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "use_shell", default_value="false", choices=["true", "false"],
            description="Deprecated compatibility flag; PAL_FINAL probe ID remains 2.",
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "probe_rigid_body_name",
            default_value="2",
            description="OptiTrack rigid-body name/id for the probe.",
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "robot_base_rigid_body_name",
            default_value="",
            description="Optional robot base ID; empty disables the base.",
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "phantom_rigid_body_name",
            default_value="1",
            description="OptiTrack rigid-body name/id for the phantom frame.",
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "us_mocap_time_offset_ms",
            default_value="0.0",
            description=(
                "Calibrated residual US-to-mocap offset in ms. Positive associates "
                "each US frame with a later mocap pose. Stored in session.json."
            ),
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "clock_mapping_lower_quantile",
            default_value="0.05",
            description=(
                "Arrival-time lower quantile used to map the native Clarius "
                "clock into ROS time while rejecting variable network delay."
            ),
        )
    )
    ld.add_action(
        DeclareLaunchArgument(
            "transforms_config_path",
            default_value=default_transforms_config,
            description="YAML file containing probe tip and transform calibration.",
        )
    )
    #co,munication with the Clarius SDK and the BOTA sensor
    wrapper_parameters = [
            {"us_image_topic_name": "us_image"},
            {"frame_id": "us_image"},
            # {"ip_address": "192.168.1.1"},
            {"ip_address": "10.160.50.119"}, #119, 56 l7hd3
            {"port": 5828},
            {"annotation_json_path": "/tmp/clarius_annotations.json"},
            {"publish_rate_hz": 60.0},
            {"max_frame_rate_hz": ParameterValue(max_frame_rate_hz, value_type=float)},
            {"speed_of_sound_m_s": ParameterValue(speed_of_sound_m_s, value_type=float)},
            {"fps_status_rate_hz": 2.0},
            {"freeze_state_rate_hz": 2.0},
            {"status_rate_hz": 10.0},
            # Dataset acquisition must preserve every received Clarius frame.
            # Frame timestamps are captured before queueing, so delayed
            # publication remains synchronizable with the mocap history.
            {"frame_buffer_mode": "queue"},
            {"frame_queue_size": 60},
            {"mono_output": ParameterValue(mono, value_type=bool)},
            {"caster_pure": ParameterValue(caster_pure, value_type=bool)},
    ]
    #node with clarisu sdk
    wrapper = Node(
        package="clarius_ros2",
        executable="clarius_wrapper",
        condition=IfCondition(start_clarius),
        output="screen",
        parameters=(
            wrapper_parameters
            + [
                # In RGBA mode Cast must remain in a process separate from
                # GLFW/ImGui: both own OpenGL contexts and the SDK offscreen
                # context fails on the first unfreeze when they coexist.
                {"mono_output": ParameterValue(
                    PythonExpression(["False if '", integrated_rgba,
                                      "'.lower() == 'true' else '", mono,
                                      "'.lower() == 'true'"]),
                    value_type=bool)},
                {"max_frame_rate_hz": ParameterValue(
                    PythonExpression(["0.0 if '", integrated_rgba,
                                      "'.lower() == 'true' else float('",
                                      max_frame_rate_hz, "')"]),
                    value_type=float)},
            ]
        ),
    )
    #node receive: US, BOTA , MOCAP
    recorder_parameters = [
        {"start_clarius": ParameterValue(start_clarius, value_type=bool)},
        {"camera_capture_required": ParameterValue(
            PythonExpression(["'", camera_mode, "' == 'record'"]), value_type=bool),
         "camera_capture_status_topic": ["/", camera_namespace, "/capture_status"]},
        {"fixed_fps": ParameterValue(LaunchConfiguration("fixed_fps"), value_type=bool)},
        {"frame_topic": "/clarius/frame"},
        {"force_sensor_topic": force_sensor_topic},
        {"force_sensor_enabled": ParameterValue(start_bota, value_type=bool)},
        {"mocap_rigid_bodies_topic": mocap_rigid_bodies_topic},
        {"probe_rigid_body_name": ParameterValue(probe_rigid_body_name, value_type=str)},
        {"robot_base_rigid_body_name": ParameterValue(robot_base_rigid_body_name, value_type=str)},
        {"phantom_rigid_body_name": ParameterValue(phantom_rigid_body_name, value_type=str)},
        {"us_mocap_time_offset_ms": ParameterValue(
            us_mocap_time_offset_ms, value_type=float)},
        {"clock_mapping_lower_quantile": ParameterValue(
            clock_mapping_lower_quantile, value_type=float)},

        {"mocap_window_before_ms": 50.0}, #50ms windows for interpoaltion samples
        {"mocap_window_after_ms": 50.0},
        {"transforms_config_path": transforms_config_path}, #transforms.yaml
        {"offline_viewer_alignment_config": offline_viewer_alignment_config}, #phantom_alignment.yaml

        # OptiTrack world is Z-up for this acquisition setup. Keep gravity in
        # that recorded world frame, matching the viewer node's -Z default.
        # The sensor-to-probe mounting rotation is applied separately.
        {"gravity_in_gravity_frame_mps2": [0.0, 0.0, -9.80665]},
        {"payload_mass_kg": bota_payload["payload_mass_kg"]},
        {"payload_com_in_force_sensor_frame_m":
            bota_payload["payload_com_in_force_sensor_frame_m"]},
        {"force_bias_n": bota_payload["force_bias_n"]},
        {"torque_bias_nm": bota_payload["torque_bias_nm"]},
        {"force_gravity_response_n_per_mps2":
            bota_payload["force_gravity_response_n_per_mps2"]},

        #define normal direction of probe
        {"probe_contact_normal_in_rigid_body": [0.0, 1.0, 0.0]},
        {"force_startup_tare": ParameterValue(force_startup_tare, value_type=bool)},
        # Before opening the viewer: settle 2 s, collect samples, then save tare.
        {"force_startup_tare_settle_s": 2.0},
        {"force_startup_tare_samples": ParameterValue(LaunchConfiguration("force_startup_tare_samples"), value_type=int)},
        {"pause_recording_while_frozen": True},
        {"dataset_output_root": dataset_output_root},
        {"operator_id": ParameterValue(LaunchConfiguration("operator_id"), value_type=int)},
        {"depth_min_cm": 1.0},
        {"depth_max_cm": 40.0},
        {"depth_default_cm": 5.0},
        {"gain_min_percent": 0.0},
        {"gain_max_percent": 100.0},
        {"gain_default_percent": 50.0},
        {"declared_probe_model": ParameterValue(
            LaunchConfiguration("declared_probe_model"), value_type=str)},
        {"declared_extended_fov": ParameterValue(
            declared_extended_fov, value_type=str)},
        {"declared_focus_depth_mm": ParameterValue(
            declared_focus_depth_mm, value_type=float)},
        {"declared_overall_gain_percent": ParameterValue(
            declared_overall_gain_percent, value_type=float)},
        {"declared_imaging_frequency_mhz": ParameterValue(
            declared_imaging_frequency_mhz, value_type=float)},
    ]
    #create the imgui node
    imgui_viewer = Node(
        package="clarius_ros2",
        executable="clarius_imgui_viewer",
        output="screen",
        condition=IfCondition(
            PythonExpression(
                [
                    "'",
                    caster_pure,
                    "'.lower() != 'true' and '",
                    use_gui,
                    "'.lower() == 'true'",
                ]
            )
        ),
        on_exit=Shutdown(),
        parameters=recorder_parameters + [{
            "camera_preview_enabled": ParameterValue(
                PythonExpression(["'", camera_mode, "' != 'off'"]), value_type=bool),
            "d405": ParameterValue(LaunchConfiguration("d405"), value_type=bool),
            "camera_preview_namespace": camera_namespace,
        }],
    )
    #or not gui
    headless_recorder = Node(
        package="clarius_ros2",
        executable="clarius_dataset_recorder",
        output="screen",
        condition=IfCondition(
            PythonExpression(
                [
                    "'",
                    caster_pure,
                    "'.lower() != 'true' and '",
                    use_gui,
                    "'.lower() != 'true'",
                ]
            )
        ),
        parameters=recorder_parameters,
    )

    #not currenctly active
    integrated_viewer = Node(
        package="clarius_ros2",
        executable="clarius_integrated_rgba",
        output="screen",
        condition=IfCondition("false"),
        on_exit=Shutdown(),
        parameters=(
            wrapper_parameters
            + recorder_parameters
            + [
                # Force the lossless 32-bit Cast path in integrated mode.
                {"mono_output": False},
                {"caster_pure": False},
                # Match the official caster: do not send maxFrameRate.
                {"max_frame_rate_hz": 0.0},
            ]
        ),
    )
    dual_cameras = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("realsense_dual_camera"), "launch", "dual_cameras.launch.py"]
            )
        ),
        condition=IfCondition(
            PythonExpression(["'", camera_mode, "' != 'off'"])
        ),
        launch_arguments={
            "camera_namespace": camera_namespace,
            "d405": LaunchConfiguration("d405"),
            "d405_serial_no": LaunchConfiguration("d405_serial_no"),
            "d415_serial_no": LaunchConfiguration("d415_serial_no"),
            "d435_serial_no": LaunchConfiguration("d435_serial_no"),
            "enable_d415": LaunchConfiguration("enable_d415"),
            "enable_d435": LaunchConfiguration("enable_d435"),
            "d415_depth_profile": LaunchConfiguration("d415_depth_profile"),
            "d415_color_profile": LaunchConfiguration("d415_color_profile"),
            "d435_depth_profile": LaunchConfiguration("d435_depth_profile"),
            "d435_color_profile": LaunchConfiguration("d435_color_profile"),
            "enable_infra1": LaunchConfiguration("camera_enable_infra1"),
            "align_depth": LaunchConfiguration("camera_align_depth"),
            "pointcloud": LaunchConfiguration("camera_pointcloud"),
            "initial_reset": LaunchConfiguration("camera_initial_reset"),
            "d415_inter_cam_sync_mode": LaunchConfiguration("d415_inter_cam_sync_mode"),
            "d435_inter_cam_sync_mode": LaunchConfiguration("d435_inter_cam_sync_mode"),
        }.items(),
    )
    realsense_recorder = Node(
        package="realsense_dual_camera",
        executable="realsense_session_recorder",
        output="screen",
        condition=IfCondition(
            PythonExpression(["'", camera_mode, "' == 'record'"])
        ),
        parameters=[{
            "d405": ParameterValue(LaunchConfiguration("d405"), value_type=bool),
            "auto_pointclouds": ParameterValue(LaunchConfiguration("camera_auto_pointclouds"), value_type=bool),
            "camera_namespace": camera_namespace,
            "session_topic": "/clarius/recording_session",
            "storage_id": "mcap",
            "storage_preset_profile": LaunchConfiguration("camera_storage_preset"),
            "mocap_rigid_bodies_topic": mocap_rigid_bodies_topic,
            "enable_d415": ParameterValue(
                LaunchConfiguration("enable_d415"), value_type=bool
            ),
            "enable_d435": ParameterValue(
                LaunchConfiguration("enable_d435"), value_type=bool
            ),
            "association_tolerance_ms": ParameterValue(
                LaunchConfiguration("camera_association_tolerance_ms"),
                value_type=float,
            ),
            "capture_contract_json": json.dumps(capture_contract),
            "handeye_calibration_directory": LaunchConfiguration("camera_handeye_calibration_directory"),
            "optitrack_extrinsics_path": LaunchConfiguration(
                "camera_extrinsics_config"
            ),
        }],
    )
    #start these nodes
    ld.add_action(dual_cameras)
    ld.add_action(realsense_recorder)
    ld.add_action(wrapper)
    ld.add_action(imgui_viewer)
    ld.add_action(headless_recorder)
    ld.add_action(integrated_viewer)
    return ld
        
