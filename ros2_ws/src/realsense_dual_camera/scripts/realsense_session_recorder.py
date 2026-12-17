#!/usr/bin/env python3
"""Record both RealSense cameras without entering the Clarius data path."""

from pathlib import Path
from ament_index_python.packages import get_package_share_directory
import os
import shutil
import signal
import subprocess
import sys
import json
import yaml
import time
import statistics
from collections import deque
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo
from geometry_msgs.msg import TransformStamped
from mocap4r2_msgs.msg import RigidBodies
from realsense2_camera_msgs.srv import DeviceInfo
from tf2_ros import Buffer, TransformListener, TransformBroadcaster
from camera_mount_calibration import load_session_calibration, pose, compose, inverse, saved_transform_pose, add_optional_ir_calibrations

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


def published_profile(contract, camera, stream):
    """Expected CameraInfo dimensions after the configured ROS depth filters."""
    width, height, fps = contract['cameras'][camera][stream]
    filters = contract.get('ros_post_processing', {})
    if stream == 'depth' and filters.get('decimation_filter.enable', False):
        magnitude = filters.get('decimation_filter.filter_magnitude', 2)
        if type(magnitude) is not int or not 1 <= magnitude <= 8:
            raise ValueError('Decimation magnitude must be an integer from 1 to 8')
        # librealsense floors the reduced image and pads each dimension to 4.
        width = ((width // magnitude + 3) // 4) * 4
        height = ((height // magnitude + 3) // 4) * 4
    return [width, height, fps]


class RealSenseSessionRecorder(Node):
    def __init__(self):
        super().__init__("realsense_session_recorder")
        self._namespace = self.declare_parameter(
            "camera_namespace", "realsense"
        ).value.strip("/")
        self._session_topic = self.declare_parameter(
            "session_topic", "/clarius/recording_session"
        ).value
        self._mocap_topic = self.declare_parameter(
            "mocap_rigid_bodies_topic", "/rigid_bodies"
        ).value
        self._d405 = self.declare_parameter("d405", False).value
        self._cameras = tuple(
            camera
            for camera in ("d415", "d435")
            if bool(self.declare_parameter(f"enable_{camera}", True).value)
        )
        self._storage_id = self.declare_parameter("storage_id", "mcap").value
        self._storage_preset = self.declare_parameter(
            "storage_preset_profile", "fastwrite"
        ).value
        self._max_cache_size = int(
            self.declare_parameter("max_cache_size", 268435456).value
        )
        self._association_tolerance_ms = float(
            self.declare_parameter("association_tolerance_ms", 25.0).value
        )
        extrinsics_path = self.declare_parameter(
            "optitrack_extrinsics_path", ""
        ).value
        self._optitrack_extrinsics = (
            Path(extrinsics_path) if extrinsics_path else None
        )
        self._handeye_directory = Path(self.declare_parameter(
            "handeye_calibration_directory",
            str(Path.home()/".ros2/easy_handeye2/calibrations")
        ).value)
        contract_text = self.declare_parameter("capture_contract_json", "").value
        contract_path = Path(os.environ.get("REALSENSE_CAPTURE_CONFIG", str(Path(get_package_share_directory("realsense_dual_camera")) / "config/capture_contract.json")))
        self._capture_contract = json.loads(contract_text or contract_path.read_text())
        if self._d405:
            first = self._capture_contract['cameras']['d415']
            first['physical_model'] = 'd405'
            for option in ('laser_power', 'emitter_enabled'):
                first['sensor'].pop(option, None)
        calibration_dir = self._optitrack_extrinsics.parent if self._optitrack_extrinsics else Path.cwd()/"calibration"
        self._mount_dir = Path(self.declare_parameter("camera_mount_directory", str(calibration_dir/"cameras")).value)
        self._mapping_path = Path(self.declare_parameter("camera_mapping_path", str(calibration_dir/"cameras/optitrack_camera_mapping.json")).value)
        self._devices = {}; self._device_futures = {}; self._optical_frames = {}
        self._live_mounts = {}; self._last_mocap = None; self._last_mocap_time = 0
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._tf_broadcaster = TransformBroadcaster(self)
        self._device_clients = {}
        self._camera_info_subscriptions = []
        self._observed_streams = {}
        for camera in self._cameras:
            base=f"/{self._namespace}/{camera}"
            self._device_clients[camera]=self.create_client(DeviceInfo,f"{base}/device_info")
            for stream in ('color', 'depth'):
                self._camera_info_subscriptions.append(self.create_subscription(
                    CameraInfo, f"{base}/{stream}/camera_info",
                    lambda msg,c=camera,s=stream:self._camera_info_received(c,s,msg), qos_profile_sensor_data))
        self._mocap_subscription=self.create_subscription(RigidBodies,self._mocap_topic,self._mocap_received,qos_profile_sensor_data)
        self._identity_timer=self.create_timer(1.,self._poll_devices)
        self._bag_process = None
        self._snapshot_process = None
        self._postprocesses = []
        self._auto_pointclouds = bool(self.declare_parameter("auto_pointclouds", True).value)
        self._active_session = None
        self._capture_failure = ""

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._capture_status = self.create_publisher(String, f"/{self._namespace}/capture_status", qos)
        self._subscription = self.create_subscription(
            String, self._session_topic, self._session_callback, qos
        )
        self._watchdog = self.create_timer(1.0, self._check_children)
        self.get_logger().info(
            f"Waiting for recording sessions on {self._session_topic}"
        )

    def _camera_info_received(self, camera, stream, msg):
        if stream == 'depth':
            self._optical_frames[camera] = msg.header.frame_id
        key = f'{camera}_{stream}'
        observed = self._observed_streams.setdefault(key, {'stamps': deque(maxlen=60)})
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if observed.get('width') != msg.width or observed.get('height') != msg.height:
            observed['stamps'].clear()
        if observed['stamps'] and stamp < observed['stamps'][-1]:
            observed['stamps'].clear()
        if not observed['stamps'] or stamp > observed['stamps'][-1]:
            observed['stamps'].append(stamp)
            observed['last_received'] = time.monotonic()
        observed.update(width=msg.width, height=msg.height)

    def _capture_problem(self):
        if self._capture_failure:
            return self._capture_failure
        if not self._cameras:
            return 'No enabled cameras'
        for camera in self._cameras:
            for stream in ('color', 'depth'):
                key = f'{camera}_{stream}'
                requested = self._capture_contract['cameras'][camera][stream]
                if requested != [1280, 720, 30]:
                    return f'{key}: capture requires 1280x720@30; no fallback allowed'
                observed = self._observed_streams.get(key)
                if not observed or time.monotonic()-observed['last_received'] > 1:
                    return f'{key}: no fresh camera stream'
                expected = published_profile(self._capture_contract, camera, stream)
                if [observed['width'], observed['height']] != expected[:2]:
                    return f'{key}: actual resolution {observed["width"]}x{observed["height"]}; required published {expected[0]}x{expected[1]}'
                stamps = list(observed['stamps'])
                if len(stamps) < 30:
                    return f'{key}: waiting for 30 timestamped frames to verify rate'
                span = stamps[-1]-stamps[0]
                fps = (len(stamps)-1)*1e9/span if span > 0 else 0
                if not 29-1e-6 <= fps <= 31+1e-6:
                    return f'{key}: observed {fps:.2f} FPS; required nominal 30 FPS (29-31 measured)'
        return ''

    def _fail_capture(self, session, reason):
        self._capture_failure = reason
        self.get_logger().error(f'Camera capture failed: {reason}. No reduced-quality fallback; restart acquisition after fixing the cameras.')
        folder = Path(session)/'realsense'
        folder.mkdir(exist_ok=True)
        (folder/'capture_failure.json').write_text(json.dumps(dict(
            state='failed', reason=reason, required_profile=[1280,720,30],
            expected_published_profiles={f'{c}_{s}': published_profile(self._capture_contract,c,s)
                for c in self._cameras for s in ('color','depth')}), indent=2)+'\n')
        msg = String(); msg.data = reason
        self._capture_status.publish(msg)

    def _save_observed_profiles(self, output_dir):
        profiles = {}
        for camera in self._cameras:
            for stream in ('color', 'depth'):
                key = f'{camera}_{stream}'
                observed = self._observed_streams.get(key)
                if not observed or time.monotonic()-observed['last_received'] > 1:
                    self.get_logger().warning(f'No fresh CameraInfo for {key}; actual profile unknown')
                    profiles[key] = {'available': False}
                    continue
                stamps = list(observed['stamps'])
                intervals = [b-a for a,b in zip(stamps,stamps[1:])]
                fps = 1e9/statistics.median(intervals) if intervals else None
                requested = self._capture_contract['cameras'][camera][stream]
                actual = [observed['width'], observed['height'], fps]
                expected = published_profile(self._capture_contract, camera, stream)
                mismatch = actual[:2] != expected[:2] or (fps is not None and abs(fps-expected[2]) > expected[2]*.1)
                profiles[key] = dict(available=True, requested_profile=requested,
                    expected_published_profile=expected,
                    observed_profile=actual, differs_from_requested=mismatch,
                    measurement='Recent CameraInfo header timestamps; image delivery must be checked in the bag')
                if mismatch:
                    self.get_logger().warning(f'{key}: requested {requested}, observed {actual}; preserve actual timestamps and inspect stream settings')
        (output_dir/'observed_profiles.json').write_text(json.dumps(profiles,indent=2)+'\n')

    def _poll_devices(self):
        for camera,client in self._device_clients.items():
            future=self._device_futures.get(camera)
            if future is not None:
                if not future.done():
                    continue
                try:
                    response=future.result()
                    if camera == 'd415' and self._d405 and response.device_name.upper().split()[-1:] != ['D405']:
                        raise ValueError(f'Expected D405, detected {response.device_name}')
                    self._devices[camera]=response.serial_number.strip()
                except Exception as error:
                    self._devices.pop(camera,None)
                    self.get_logger().warning(f"Camera identity unavailable for {camera}: {error}")
                self._device_futures.pop(camera,None)
            if client.service_is_ready():
                self._device_futures[camera]=client.call_async(DeviceInfo.Request())
            else:
                self._devices.pop(camera,None)

    def _prepare_calibration(self):
        missing=[c for c in self._cameras if not self._devices.get(c) or not self._optical_frames.get(c)]
        if missing:
            raise ValueError(f"Waiting for camera device_info and CameraInfo: {missing}")
        if self._last_mocap is None or time.monotonic()-self._last_mocap_time>1:
            raise ValueError("No fresh OptiTrack poses")
        use_d405 = getattr(self, '_d405', False) and 'd415' in self._cameras
        models = {c: ('d405' if use_d405 and c == 'd415' else c) for c in self._cameras}
        if use_d405 and self._optical_frames['d415'] != 'd415_depth_optical_frame':
            raise ValueError('Unexpected optical frame in the D405 acquisition slot')
        doc,mapping,sources=load_session_calibration(self._mount_dir,self._mapping_path,
            {model:self._devices[c] for c,model in models.items()},
            {model:('d405_depth_optical_frame' if model == 'd405' else self._optical_frames[c])
             for c,model in models.items()},
            getattr(self,"_optitrack_extrinsics",None),
            handeye_directory=getattr(self,"_handeye_directory",None))
        mounts={}
        for camera,entry in doc['cameras'].items():
            fixed = entry.get('calibration_mode') == 'fixed_world'
            if fixed and self._last_mocap.header.frame_id != entry['parent_frame']:
                raise ValueError(f"OptiTrack world frame differs from saved hand-eye calibration for {camera}")
            if not fixed and not any(b.rigid_body_name==entry['rigid_body_name'] for b in self._last_mocap.rigidbodies):
                raise ValueError(f"Camera body {entry['rigid_body_name']} not tracked for {camera}")
            # RealSense publishes link -> optical factory TF. Connect the root
            # link to mocap world, avoiding a second parent for the optical frame.
            cad = entry.get('cad_mounting_estimate') if entry.get('calibration_mode') == 'factory_only' else None
            if entry.get('calibration_mode') == 'factory_only' and not cad:
                continue
            slot = 'd415' if camera == 'd405' else camera
            base=f"{slot}_link"
            tf=self._tf_buffer.lookup_transform(self._optical_frames[slot],base,Time()).transform
            depth_T_link=pose([tf.translation.x,tf.translation.y,tf.translation.z],
                [tf.rotation.x,tf.rotation.y,tf.rotation.z,tf.rotation.w])
            if cad:
                # The marker fit places camera_link. Convert with the connected unit's factory TF.
                rb_link = saved_transform_pose(cad['rigid_body_T_reference_frame'])
                translation, quaternion = compose(rb_link, inverse(depth_T_link))
                entry.update(calibration_mode='cad_factory',
                             rigid_body_T_reference_frame=dict(translation_m=translation, quaternion_xyzw=quaternion))
            mount=entry['world_T_reference_frame' if fixed else 'rigid_body_T_reference_frame']
            # Use the saved composed mount directly. The two hand-eye inputs
            # remain provenance and are never recomposed/refitted at record time.
            body_T_depth=saved_transform_pose(mount)
            mounts[slot]=(None if fixed else entry['rigid_body_name'],base,compose(body_T_depth,depth_T_link),entry['camera_serial'])
        self._live_mounts=mounts
        # Optional visualization metadata never changes published TF or capture gates.
        if self._last_mocap.header.frame_id == 'map':
            add_optional_ir_calibrations(doc, sources, getattr(self, '_handeye_directory', None),
                                         self.get_logger().info, mount_directory=self._mount_dir)
        if use_d405:
            mapping = dict(mapping, d405=mapping['d415'], first_camera_model='d405')
            doc['cameras']['d405']['recorded_depth_frame'] = self._optical_frames['d415']
        return doc,mapping,sources

    def _mocap_received(self,msg):
        self._last_mocap=msg;self._last_mocap_time=time.monotonic()
        if self._active_session is None or not msg.header.frame_id:
            return
        bodies={b.rigid_body_name:b for b in msg.rigidbodies};transforms=[]
        for camera,(body_id,base,body_T_link,serial) in self._live_mounts.items():
            if self._devices.get(camera)!=serial:
                self.get_logger().error(f"Camera identity changed during recording: {camera}; stopping acquisition")
                self._stop();return
            if body_id is None:
                if msg.header.frame_id != 'map':
                    self.get_logger().error('OptiTrack world frame changed; stopping fixed-camera acquisition')
                    self._stop();return
                t,r=body_T_link
            else:
                body=bodies.get(body_id)
                if body is None:continue
                p=body.pose.position;q=body.pose.orientation
                try:t,r=compose(pose([p.x,p.y,p.z],[q.x,q.y,q.z,q.w]),body_T_link)
                except ValueError:continue
            tf=TransformStamped();tf.header=msg.header;tf.child_frame_id=base
            tf.transform.translation.x,tf.transform.translation.y,tf.transform.translation.z=t
            tf.transform.rotation.x,tf.transform.rotation.y,tf.transform.rotation.z,tf.transform.rotation.w=r
            transforms.append(tf)
        if transforms:self._tf_broadcaster.sendTransform(transforms)

    def _camera_topics(self):
        root = f"/{self._namespace}"
        topics = []
        for camera in self._cameras:
            base = f"{root}/{camera}"
            topics.extend(
                [
                    f"{base}/color/image_raw",
                    f"{base}/color/camera_info",
                    f"{base}/color/metadata",
                    f"{base}/depth/image_rect_raw",
                    f"{base}/depth/camera_info",
                    f"{base}/depth/metadata",
                    f"{base}/infra1/image_rect_raw",
                    f"{base}/infra1/camera_info",
                    f"{base}/infra1/metadata",
                    f"{base}/extrinsics/depth_to_color",
                ]
            )
        topics.extend([self._mocap_topic, "/tf", "/tf_static"])
        return topics

    def _session_callback(self, message):
        requested = message.data.strip()
        if requested:
            if self._active_session == requested and self._bag_running():
                return
            if self._active_session is not None:
                self.get_logger().error(
                    "Received a new session while the previous RealSense bag is active"
                )
                return
            self._start(Path(requested))
        elif self._active_session is not None:
            self._stop()

    def _start(self, session):
        if not self._cameras:
            self.get_logger().error(
                "camera_mode=record requires at least one enabled RealSense camera"
            )
            return
        if not session.is_absolute() or not session.is_dir():
            self.get_logger().error(
                f"Refusing invalid Clarius session directory: {session}"
            )
            return

        output_dir = session / "realsense"
        bag_dir = output_dir / "raw_bag"
        if bag_dir.exists():
            self.get_logger().error(f"RealSense bag already exists: {bag_dir}")
            return
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "capture_contract.json").write_text(json.dumps(self._capture_contract, indent=2)+"\n")
        self._save_observed_profiles(output_dir)
        problem = self._capture_problem()
        if problem:
            self._fail_capture(session, problem)
            return
        try:
            calibration, mapping, sources = self._prepare_calibration()
        except Exception as error:
            self._live_mounts={}
            self._fail_capture(session, str(error))
            return
        (output_dir / "optitrack_extrinsics.yaml").write_text(yaml.safe_dump(calibration,sort_keys=False))
        (output_dir / "camera_mapping.json").write_text(json.dumps(mapping,indent=2)+"\n")
        for name,raw in sources.items():
            (output_dir/name).write_bytes(raw)
        for camera,entry in calibration['cameras'].items():
            self.get_logger().info(f"Applied {camera} serial {entry['camera_serial']}: {entry.get('source_handeye_file', entry.get('source_mount_file'))} ({entry['calibration_mode']}) -> {entry['reference_frame']}")

        command = [
            "ros2",
            "bag",
            "record",
            "--output",
            str(bag_dir),
            "--storage",
            self._storage_id,
            "--storage-preset-profile",
            self._storage_preset,
            "--max-cache-size",
            str(self._max_cache_size),
            "--disable-keyboard-controls",
            "--topics",
            *self._camera_topics(),
        ]
        try:
            self._bag_process = subprocess.Popen(command, start_new_session=True)
        except OSError as error:
            self._fail_capture(session, f"Could not start rosbag recorder: {error}")
            return

        self._active_session = str(session)
        calibration_path = output_dir / "factory_calibration.yaml"
        snapshot_command = [
            "ros2",
            "run",
            "realsense_dual_camera",
            "snapshot_factory_calibration",
            str(calibration_path),
            "--namespace",
            self._namespace,
        ]
        for camera in self._cameras:
            snapshot_command.extend(["--camera", camera])
        try:
            self._snapshot_process = subprocess.Popen(snapshot_command)
        except OSError as error:
            self.get_logger().warning(
                f"Could not start RealSense calibration snapshot: {error}"
            )
        self.get_logger().info(
            f"Recording raw RealSense data in {bag_dir} "
            f"(storage={self._storage_id}, preset={self._storage_preset}, "
            f"cache={self._max_cache_size} bytes)"
        )

    @staticmethod
    def _terminate(process, label, logger):
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGINT)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=20.0)
        except subprocess.TimeoutExpired:
            logger.warning(f"{label} did not stop after SIGINT; sending SIGTERM")
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5.0)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                logger.error(f"{label} did not stop cleanly")

    def _stop(self):
        session = self._active_session
        self._terminate(self._bag_process, "RealSense rosbag recorder", self.get_logger())
        self._bag_process = None

        if self._snapshot_process is not None:
            try:
                self._snapshot_process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.get_logger().warning(
                    "RealSense calibration snapshot is still completing"
                )

        if session is not None and not self._capture_failure:
            command = [
                "ros2",
                "run",
                "realsense_dual_camera",
                "finalize_session_cameras",
                session,
                "--namespace",
                self._namespace,
                "--tolerance-ms",
                str(self._association_tolerance_ms),
                "--wait-for-session",
                "180",
            ]
            for camera in self._cameras:
                command.extend(["--camera", camera])
            if not self._auto_pointclouds:
                command.append("--no-pointclouds")
            try:
                log_path = Path(session) / "realsense/postprocess.log"
                with log_path.open("a") as log:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                self._postprocesses.append((process, session))
                self.get_logger().info(f"Camera previews/point clouds processing in background: {log_path}")
            except OSError as error:
                self.get_logger().error(f"Could not start camera post-processing: {error}")
        self.get_logger().info(f"Stopped RealSense recording for {session}")
        self._active_session = None

    def _bag_running(self):
        return self._bag_process is not None and self._bag_process.poll() is None

    def _check_children(self):
        problem = self._capture_problem()
        if self._active_session is not None and problem:
            self._fail_capture(self._active_session, problem)
            self._stop()
        msg = String(); msg.data = problem or 'ready'
        self._capture_status.publish(msg)
        if self._active_session is not None and not self._bag_running():
            return_code = self._bag_process.returncode
            self.get_logger().error(
                f"RealSense rosbag recorder exited unexpectedly with code {return_code}"
            )
            self._fail_capture(self._active_session, f'rosbag recorder exited with code {return_code}')
            self._bag_process = None
            self._active_session = None
        pending = []
        for process, session in self._postprocesses:
            code = process.poll()
            if code is None:
                pending.append((process, session))
            elif code == 0:
                self.get_logger().info(f"Camera previews/point clouds ready: {session}")
            else:
                self.get_logger().error(f"Camera post-processing failed ({code}): {session}/realsense/postprocess.log")
        self._postprocesses = pending

    def close(self):
        if self._active_session is not None:
            self._stop()


def main(args=None):
    rclpy.init(args=args)
    node = RealSenseSessionRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main(sys.argv)
