"""Discover live topics and frames, publish timestamped poses, then start easy_handeye2."""
import math
import subprocess
import sys
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from geometry_msgs.msg import TransformStamped
from mocap4r2_msgs.msg import RigidBodies
from cv_bridge import CvBridge
from tf2_ros import TransformBroadcaster
from transforms3d.quaternions import mat2quat
from ament_index_python.packages import get_package_prefix
from .preview import Preview
from .detector import detector_parameters
from .ir_processing import filter_ir, validate_ir_filter

class Tracking(Node):
    def __init__(self):
        super().__init__('optitrack_tracking')
        cv2.setNumThreads(1)
        defaults = {'calibration_sensor':'rgb','ir_median_kernel':3,'camera_serial':'','model':'d415','marker_length':0.13,'dictionary':'DICT_4X4_50',
                    'marker_id':2,'rigid_body_id':'12','image_topic':'','camera_info_topic':'',
                    'aruco_min_marker_distance_rate':0.03,'aruco_thresh_window_max':53,'aruco_thresh_window_step':10,'aruco_refine_corners':True,
                    'rigid_bodies_topic':'','gui':True,'preview':True}
        for k,v in defaults.items(): self.declare_parameter(k,v)
        self.cfg = {k:self.get_parameter(k).value for k in defaults}
        if not math.isfinite(self.cfg['marker_length']) or self.cfg['marker_length'] <= 0:
            raise ValueError('marker_length must be positive, in metres')
        self.sensor = self.cfg['calibration_sensor']
        if self.sensor not in ('rgb', 'ir'):
            raise ValueError('calibration_sensor must be rgb or ir')
        validate_ir_filter(self.cfg['ir_median_kernel'])
        if self.sensor == 'ir':
            self.get_logger().info(f"IR isolated-bright-speckle filter kernel={self.cfg['ir_median_kernel']}; full image resolution, no resizing or temporal averaging.")
        dictionary = self.cfg['dictionary']
        supported = tuple(f'DICT_{size}X{size}_{count}'
                          for size in (4, 5, 6, 7) for count in (50, 100, 250, 1000))
        if dictionary not in supported:
            raise ValueError(f'Unsupported ArUco dictionary {dictionary!r}; choose one of {supported}')
        self.dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,dictionary))
        self.detector_parameters = detector_parameters(self.cfg['aruco_thresh_window_max'],
            self.cfg['aruco_thresh_window_step'], self.cfg['aruco_refine_corners'], self.cfg['aruco_min_marker_distance_rate'])
        self.get_logger().info(f"ArUco {dictionary}, target ID {self.cfg['marker_id']}: "
            f"threshold windows 3..{self.detector_parameters.adaptiveThreshWinSizeMax} "
            f"step {self.detector_parameters.adaptiveThreshWinSizeStep}, "
            f"subpixel refinement={self.cfg['aruco_refine_corners']}, minimum marker distance rate={self.cfg['aruco_min_marker_distance_rate']}")
        self.bridge = CvBridge()
        self.tf = TransformBroadcaster(self)
        self.info = None
        self.last_image = time.monotonic()
        self.image_count = 0
        self.rate_start = time.monotonic()
        self.world = None
        self.camera = None
        self.children = []
        self.subs = {}
        self.model = self.cfg['model']
        self.calibration_name = self.model+'_optitrack_probe2'+('_ir' if self.sensor == 'ir' else '')
        self.probe = self.model+'_calibration_probe_2'
        self.marker = self.model+f"_aruco_{self.cfg['marker_id']}"+('_ir' if self.sensor == 'ir' else '')
        from .auto_binding import CameraBinding
        self.binding = CameraBinding(self.model, self.cfg['camera_serial'], self.cfg['rigid_body_id'], self.marker, sensor=self.sensor)
        if self.sensor == 'ir':
            self.get_logger().info('IR calibration saves separately as '+self.calibration_name+'; after Save, 200 fresh camera-body poses bind IR to the camera markers. Keep the camera stationary until Saved calibration applied. RGB remains unchanged.')
        self.preview = Preview(self.model+' '+self.sensor.upper(), self.get_logger(), self.cfg['marker_id'], self.cfg['marker_length'], dictionary) if self.cfg['preview'] else None
        if self.preview:
            self.create_timer(1/30, self.preview.show)
        self.create_timer(1., self.discover)
        self.create_timer(1., self.start_calibrator)
        self.create_timer(10., self.health)
        self._sync_error = None
        self.create_timer(1., self.sync_calibrations)

    def sync_calibrations(self):
        if self.binding is None:
            return
        try:
            previous_pending = self.binding.pending_signature
            if self.binding.apply_saved():
                self.get_logger().info(f'Saved calibration applied: {self.model}, serial {self.binding.serial}, camera body {self.binding.body}')
            elif self.binding.pending_signature != previous_pending:
                self.get_logger().info(f'Calibration Save detected: collecting 200 NEW OptiTrack poses for camera body {self.binding.body}. Keep the camera stationary until Saved calibration applied.')
            self._sync_error = None
        except Exception as error:
            if str(error) != self._sync_error:
                self.get_logger().error(f'Calibration sync failed; active calibration retained: {error}')
                self._sync_error = str(error)

    def discover(self):
        topics = dict(self.get_topic_names_and_types())
        for key, typ, cls, callback in [
            ('image_topic','sensor_msgs/msg/Image',Image,self.image),
            ('camera_info_topic','sensor_msgs/msg/CameraInfo',CameraInfo,self.camera_info),
            ('rigid_bodies_topic','mocap4r2_msgs/msg/RigidBodies',RigidBodies,self.bodies)]:
            if key in self.subs: continue
            explicit = self.cfg[key]
            candidates = [t for t,types in topics.items() if typ in types and
                          (t == explicit if explicit else
                           (True if key == 'rigid_bodies_topic' else
                            self.model in t.split('/') and ('/infra1/' if self.sensor == 'ir' else '/color/') in t and
                            (t.endswith('/image_rect_raw' if self.sensor == 'ir' else '/image_raw') if key == 'image_topic' else t.endswith('/camera_info'))))]
            if len(candidates) == 1:
                self.subs[key] = self.create_subscription(cls,candidates[0],callback,qos_profile_sensor_data)
                self.get_logger().info(f'{key}: {candidates[0]}')
            else:
                self.get_logger().warning(f'Waiting for unique {key}: {candidates}; override launch argument if needed',throttle_duration_sec=10.)

    def health(self):
        elapsed = time.monotonic() - self.rate_start
        self.get_logger().info(f"{self.sensor.upper()} callback rate: {self.image_count/elapsed:.1f} fps; last image {time.monotonic()-self.last_image:.1f}s ago")
        self.image_count = 0
        self.rate_start = time.monotonic()

    def camera_info(self, msg):
        if msg.k[0] > 0 and msg.header.frame_id:
            if self.info is None:
                self.get_logger().info(f"Live intrinsics: {msg.width}x{msg.height}, frame={msg.header.frame_id}, K={list(msg.k)}, D={list(msg.d)}")
            self.info = msg

    def bodies(self,msg):
        binding = getattr(self, 'binding', None)
        if binding:
            for body in msg.rigidbodies:
                if body.rigid_body_name == binding.body:
                    p, q = body.pose.position, body.pose.orientation
                    binding.observe(msg.header.frame_id, [p.x,p.y,p.z], [q.x,q.y,q.z,q.w])
        for body in msg.rigidbodies:
            if body.rigid_body_name != self.cfg['rigid_body_id']: continue
            q = body.pose.orientation
            xyz = body.pose.position
            vals = [xyz.x,xyz.y,xyz.z,q.x,q.y,q.z,q.w]
            if not msg.header.frame_id or not all(math.isfinite(x) for x in vals): return
            norm = np.linalg.norm(vals[3:])
            if abs(norm-1.) > 0.01: return
            if self.world and self.world != msg.header.frame_id:
                raise RuntimeError('OptiTrack frame changed during calibration')
            self.world = msg.header.frame_id
            t = TransformStamped()
            t.header = msg.header
            t.child_frame_id = self.probe
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = vals[:3]
            t.transform.rotation = q
            self.tf.sendTransform(t)

    def image(self,msg):
        self.last_image = time.monotonic()
        self.image_count += 1
        gray = self.bridge.imgmsg_to_cv2(msg,desired_encoding='mono8')
        is_ir = getattr(self, 'sensor', 'rgb') == 'ir'
        if is_ir:
            gray = filter_ir(gray, self.cfg.get('ir_median_kernel', 3))
        corners, ids, rejected = cv2.aruco.detectMarkers(gray,self.dictionary,parameters=self.detector_parameters)
        preview = getattr(self, 'preview', None)
        frame = None
        if preview and preview.enabled:
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if is_ir else self.bridge.imgmsg_to_cv2(msg,desired_encoding='bgr8')
        def display(status, pose=None):
            if frame is not None: preview.update(frame,corners,ids,status,pose)
        info = self.info
        if info is None:
            display('Waiting for CameraInfo'); return
        if (msg.width,msg.height,msg.header.frame_id) != (info.width,info.height,info.header.frame_id):
            display('CameraInfo/image frame or size mismatch'); return
        if info.distortion_model not in ('plumb_bob','rational_polynomial'):
            display('Unsupported camera distortion model')
            self.get_logger().error(f'Unsupported distortion: {info.distortion_model}',throttle_duration_sec=10.)
            return
        indices = np.flatnonzero(ids.flatten() == self.cfg['marker_id']) if ids is not None else []
        if len(indices) != 1:
            detected = ids.flatten().tolist() if ids is not None else []
            display(f"Target {self.cfg['marker_id']} absent; detected IDs {detected}; rejected candidates {len(rejected)}"
                    if len(indices) == 0 else f"Multiple markers with ID {self.cfg['marker_id']} - pose rejected")
            return
        if getattr(self, 'sensor', 'rgb') == 'ir':
            # infra1/image_rect_raw is rectified: P supplies its intrinsics.
            k = np.asarray(info.p).reshape(3,4)[:, :3].copy()
            d = np.zeros(5)
            if not np.isfinite(k).all() or k[0,0] <= 0 or k[1,1] <= 0:
                display('Invalid rectified IR CameraInfo projection matrix'); return
        else:
            k = np.asarray(info.k).reshape(3,3)
            d = np.asarray(info.d)
        rv,tv,_ = cv2.aruco.estimatePoseSingleMarkers([corners[indices[0]]], self.cfg['marker_length'],k,d)
        if not np.isfinite(tv).all() or tv[0,0,2] <= 0:
            display('Invalid marker pose'); return
        display(f"Marker {self.cfg['marker_id']} detected - {self.cfg['marker_length']*1000:g} mm", (k,d,rv[0,0],tv[0,0],self.cfg['marker_length']))
        rot,_ = cv2.Rodrigues(rv[0,0])
        qw,qx,qy,qz = mat2quat(rot)
        t = TransformStamped()
        t.header = msg.header
        t.child_frame_id = self.marker
        t.transform.translation.x,t.transform.translation.y,t.transform.translation.z = map(float,tv[0,0])
        t.transform.rotation.x,t.transform.rotation.y,t.transform.rotation.z,t.transform.rotation.w = map(float,(qx,qy,qz,qw))
        self.tf.sendTransform(t)
        if self.camera and self.camera != msg.header.frame_id:
            raise RuntimeError('Camera frame changed during calibration')
        self.camera = msg.header.frame_id

    def start_calibrator(self):
        if self.children:
            for index, process in enumerate(self.children):
                code = process.poll()
                if code is not None and not getattr(process, '_exit_reported', False):
                    process._exit_reported = True
                    if index == 0:
                        self.get_logger().error(f'Calibration server exited ({code}); preview continues. Restart launch to resume calibration.')
                    else:
                        self.get_logger().info(f'Calibration GUI closed ({code}); tracking and preview continue.')
            return
        if not self.world or not self.camera: return
        params = {'name':self.calibration_name, 'calibration_type':'eye_on_base',
                  'robot_base_frame':self.world,'robot_effector_frame':self.probe,
                  'tracking_base_frame':self.camera,'tracking_marker_frame':self.marker}
        args = ['--ros-args']
        for key,value in params.items(): args += ['-p',f'{key}:={value}']
        from easy_handeye2 import CALIBRATION_NAMESPACE
        from easy_handeye2 import __dict__ as constants
        for value in sorted({v for v in constants.values() if isinstance(v,str) and v.startswith(CALIBRATION_NAMESPACE) and v != CALIBRATION_NAMESPACE}):
            args += ['-r',f'{value}:=/{self.model}{value}']
        if self.binding:
            self.binding.begin()
        self.get_logger().info(f'Calibration camera: {self.model}, sensor {self.sensor}, serial {self.cfg["camera_serial"]}; target body {self.cfg["rigid_body_id"]}')
        prefix = get_package_prefix('easy_handeye2')+'/lib/easy_handeye2/'
        executables = ['handeye_server'] + (['rqt_calibrator.py'] if self.cfg['gui'] else [])
        for executable in executables:
            gui_args = ['--force-discover'] if executable == 'rqt_calibrator.py' else []
            self.children.append(subprocess.Popen([sys.executable,prefix+executable]+gui_args+args))
        self.get_logger().info(f'Calibration ready: {params}')

    def close(self):
        if self.preview: self.preview.close()
        for p in self.children:
            if p.poll() is None: p.terminate()
        for p in self.children:
            try: p.wait(timeout=5)
            except subprocess.TimeoutExpired: p.kill(); p.wait()

def main(args=None):
    rclpy.init(args=args)
    node = Tracking()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
