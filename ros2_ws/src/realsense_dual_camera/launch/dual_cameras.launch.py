"""Start two isolated instances of the official RealSense ROS node."""

import json
import os
import subprocess
from pathlib import Path
from ament_index_python.packages import get_package_share_directory

# Keep the recorded d435 slot/frame names. D435if shares PID 0B3A with
# D435i and librealsense 2.59.2 reports it as D435I.
DEVICE_TYPES = {"d405": "d405$", "d415": "d415", "d435": "d435i(f)?$"}
DEVICE_NAMES = {"d405": {"D405"}, "d415": {"D415"}, "d435": {"D435I", "D435IF"}}

def _contract():
    path = Path(os.environ.get("REALSENSE_CAPTURE_CONFIG", str(Path(get_package_share_directory("realsense_dual_camera")) / "config/capture_contract.json")))
    data = json.loads(path.read_text())
    if data["schema_version"] != 1:
        raise RuntimeError("Unsupported RealSense capture contract")
    for camera in data["cameras"].values():
        if camera["depth"] != [1280, 720, 30] or camera["color"] != [1280, 720, 30]:
            raise RuntimeError("Capture requires depth 1280x720@30 and RGB 1280x720@30")
    return data

def _profile(values):
    return "x".join(map(str, values))

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _serial_for_driver(value):
    """Keep numeric serials as strings despite ROS 2 parameter coercion."""
    value = value.strip()
    if not value:
        return ""
    return value if value.startswith("_") else "_" + value


def _as_bool(name):
    return ParameterValue(LaunchConfiguration(name), value_type=bool)


def _as_int(name):
    return ParameterValue(LaunchConfiguration(name), value_type=int)


def _camera_node(context, model, device_type):
    serial = _serial_for_driver(LaunchConfiguration(f"{model}_serial_no").perform(context))
    contract = _contract()
    cfg = contract["cameras"][model]
    sensor = cfg["sensor"]
    if int(LaunchConfiguration(f"{model}_inter_cam_sync_mode").perform(context)) != sensor["inter_cam_sync_mode"]:
        raise RuntimeError("Sync mode differs from shared capture contract")
    for stream in ("depth", "color"):
        if LaunchConfiguration(f"{model}_{stream}_profile").perform(context) != _profile(cfg[stream]):
            raise RuntimeError("Profile differs from shared capture_contract.json; edit the shared file for both viewer and dataset")
    for name, expected in (("align_depth", contract["align_depth"]), ("enable_infra1", contract["enable_infra1"])):
        if (LaunchConfiguration(name).perform(context).lower() == "true") != expected:
            raise RuntimeError(f"{name} differs from shared capture contract")
    return Node(
        package="realsense2_camera",
        executable="realsense2_camera_node",
        namespace=LaunchConfiguration("camera_namespace"),
        name=model,
        output="screen",
        emulate_tty=True,
        condition=IfCondition(LaunchConfiguration(f"enable_{model}")),
        parameters=[{
            "camera_name": model,
            "camera_namespace": LaunchConfiguration("camera_namespace"),
            "serial_no": serial,
            "device_type": device_type,
            "initial_reset": _as_bool("initial_reset"),
            "enable_color": True,
            "enable_depth": True,
            "enable_infra": False,
            "enable_infra1": _as_bool("enable_infra1"),
            "enable_infra2": False,
            "enable_accel": False,
            "enable_gyro": False,
            "enable_motion": False,
            "enable_rgbd": False,
            "enable_sync": True,
            "align_depth.enable": _as_bool("align_depth"),
            "pointcloud.enable": _as_bool("pointcloud"),
            "publish_tf": True,
            "depth_module.depth_format": "Z16",
            "depth_module.infra1_format": "Y8",
            "rgb_camera.color_format": "RGB8",
            "depth_module.enable_auto_exposure": sensor["auto_exposure"],
            "depth_module.exposure": int(sensor["exposure_us"]),
            "depth_module.gain": int(sensor["gain"]),
            **({"depth_module.color_profile": LaunchConfiguration("d415_color_profile"),
                "depth_module.color_format": "RGB8"} if device_type == DEVICE_TYPES["d405"] else {
                "depth_module.laser_power": float(sensor["laser_power"]),
                "depth_module.emitter_enabled": sensor["emitter_enabled"]}),
            "rgb_camera.enable_auto_exposure": sensor["color_auto_exposure"],
            "rgb_camera.enable_auto_white_balance": sensor["color_auto_white_balance"],
            "spatial_filter.enable": contract["spatial_filter"],
            "temporal_filter.enable": contract["temporal_filter"],
            # ROS-only post-processing; both camera instances use these defaults.
            # Sensor capture profiles remain unchanged by depth decimation.
            **contract.get("ros_post_processing", {}),
            "depth_module.depth_profile": LaunchConfiguration(
                f"{model}_depth_profile"
            ),
            "depth_module.infra_profile": LaunchConfiguration(f"{model}_depth_profile"),
            "rgb_camera.color_profile": LaunchConfiguration(
                f"{model}_color_profile"
            ),
            "depth_module.inter_cam_sync_mode": _as_int(
                f"{model}_inter_cam_sync_mode"
            ),
        }],
    )


def _sdk_devices():
    """Read camera and ASIC identities separately from the installed SDK."""
    try:
        result = subprocess.run(['rs-enumerate-devices', '-S'], capture_output=True,
                                text=True, check=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f'Cannot enumerate RealSense camera identities: {exc}') from exc
    devices = []
    current = None
    for line in result.stdout.splitlines():
        if line.strip() == 'Device info:':
            current = {}
            devices.append(current)
        elif current is not None and ':' in line:
            key, value = line.split(':', 1)
            current[key.strip()] = value.strip()
    return devices


def _require_usb3(model, serial="", usb_root=Path("/sys/bus/usb/devices"), sdk_devices=None):
    """Bind SDK camera identity to its USB device and verify negotiated speed."""
    serial = serial.lstrip("_")
    devices = _sdk_devices() if sdk_devices is None else sdk_devices
    candidates = [d for d in devices if d.get('Name', '').upper().split()[-1:]
                  and d['Name'].upper().split()[-1] in DEVICE_NAMES[model]
                  and (not serial or d.get('Serial Number') == serial)]
    if len(candidates) != 1:
        raise RuntimeError(f"{model}: expected one connected camera, found {len(candidates)}; check connection/serial (use camera Serial Number, not ASIC serial)")
    selected = candidates[0]
    actual_serial = selected.get('Serial Number', '')
    if not actual_serial:
        raise RuntimeError(f"{model}: SDK did not report a camera Serial Number")
    # In USB 2 mode the device may omit its sysfs serial attribute. Report
    # the negotiated SDK link before attempting the stricter sysfs binding.
    descriptor = selected.get('Usb Type Descriptor', '')
    try:
        sdk_usb2 = float(descriptor) < 3.0
    except ValueError:
        sdk_usb2 = False
    if sdk_usb2:
        raise RuntimeError(f"{model} ({actual_serial}): USB 3 required; SDK reports USB {descriptor}. "
                           "Reconnect using a USB 3 cable/port; acquisition blocked.")
    usb_serials = {value for value in (actual_serial, selected.get('Asic Serial Number')) if value}
    matches = []
    for device in usb_root.iterdir():
        try:
            product = (device / "product").read_text().strip()
            usb_model = product.upper().split()[-1:]
            if "RealSense" not in product or not usb_model or "D" + usb_model[0].removeprefix("D") not in DEVICE_NAMES[model]:
                continue
            if (device / "serial").read_text().strip() not in usb_serials:
                continue
            matches.append((device / "speed").read_text().strip())
        except OSError:
            continue
    if len(matches) != 1:
        raise RuntimeError(f"{model} ({actual_serial}): expected one matching USB device, found {len(matches)}")
    speed = matches[0]
    try:
        usb3 = float(speed) >= 5000
    except ValueError:
        usb3 = False
    if not usb3:
        raise RuntimeError(f"{model} ({actual_serial}): USB 3 required; negotiated {speed} Mbit/s. "
                           "Connect a USB 3 cable/port; acquisition blocked.")
    return actual_serial


def _launch_cameras(context):
    d415_serial = _serial_for_driver(
        LaunchConfiguration("d415_serial_no").perform(context)
    )
    d435_serial = _serial_for_driver(
        LaunchConfiguration("d435_serial_no").perform(context)
    )
    substitute = IfCondition(LaunchConfiguration("d405")).evaluate(context)
    if substitute:
        d415_serial = _serial_for_driver(LaunchConfiguration("d405_serial_no").perform(context))
    if d415_serial and d435_serial and d415_serial == d435_serial:
        raise RuntimeError("D415 and D435if must not use the same serial number")

    enabled = [model for model in ("d415", "d435")
               if LaunchConfiguration(f"enable_{model}").perform(context).lower() in ("true", "1")]
    # Validate every enabled camera before starting either driver. Bind the
    # driver to the verified serial even when the user selected by model.
    devices = _sdk_devices() if enabled else []
    for model in enabled:
        physical = "d405" if model == "d415" and substitute else model
        serial = _require_usb3(physical, LaunchConfiguration(f"{physical}_serial_no").perform(context), sdk_devices=devices)
        context.launch_configurations[f"{model}_serial_no"] = serial
    return [_camera_node(context, model, DEVICE_TYPES["d405" if model == "d415" and substitute else model])
            for model in enabled]


def generate_launch_description():
    contract = _contract()
    arguments = [
        DeclareLaunchArgument("d405", default_value="false"),
        DeclareLaunchArgument("d405_serial_no", default_value=""),
        DeclareLaunchArgument(
            "camera_namespace",
            default_value="realsense",
            description="Common namespace; camera names remain d415 and d435.",
        ),
        DeclareLaunchArgument(
            "d415_serial_no",
            default_value="",
            description="D415 serial. The launch file adds the ROS-required '_' prefix.",
        ),
        DeclareLaunchArgument(
            "d435_serial_no",
            default_value="250122073492",
            description="D435if serial (empty: discover one D435I/D435IF). The launch file adds the ROS-required '_' prefix.",
        ),
        DeclareLaunchArgument("enable_infra1", default_value=str(contract["enable_infra1"]).lower(), description="Recordable left IR stream for tool tracking; matches depth profile."),
        DeclareLaunchArgument("enable_d415", default_value="true"),
        DeclareLaunchArgument("enable_d435", default_value="true"),
        DeclareLaunchArgument(
            "d415_depth_profile",
            default_value=_profile(contract["cameras"]["d415"]["depth"]),
            description="D415 depth profile.",
        ),
        DeclareLaunchArgument(
            "d415_color_profile",
            default_value=_profile(contract["cameras"]["d415"]["color"]),
            description="D415 colour profile.",
        ),
        DeclareLaunchArgument(
            "d435_depth_profile",
            default_value=_profile(contract["cameras"]["d435"]["depth"]),
            description="D435 depth profile.",
        ),
        DeclareLaunchArgument(
            "d435_color_profile",
            default_value=_profile(contract["cameras"]["d435"]["color"]),
            description="D435 colour profile.",
        ),
        DeclareLaunchArgument(
            "align_depth",
            default_value="false",
            description="Publish depth resampled into the colour frame.",
        ),
        DeclareLaunchArgument(
            "pointcloud",
            default_value="false",
            description="Publish point clouds (disabled to limit acquisition bandwidth).",
        ),
        DeclareLaunchArgument(
            "initial_reset",
            default_value="false",
            description="Reset each device before opening it.",
        ),
        DeclareLaunchArgument(
            "d415_inter_cam_sync_mode",
            default_value=str(contract["cameras"]["d415"]["sensor"]["inter_cam_sync_mode"]),
            description="0=off, 1=master, 2=slave; requires a hardware sync cable.",
        ),
        DeclareLaunchArgument(
            "d435_inter_cam_sync_mode",
            default_value=str(contract["cameras"]["d435"]["sensor"]["inter_cam_sync_mode"]),
            description="0=off, 1=master, 2=slave; requires a hardware sync cable.",
        ),
    ]
    return LaunchDescription(arguments + [OpaqueFunction(function=_launch_cameras)])
