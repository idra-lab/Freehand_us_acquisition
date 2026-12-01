from types import SimpleNamespace
import cv2
import numpy as np
import pytest
from cv_bridge import CvBridge
from sensor_msgs.msg import CameraInfo
from mocap4r2_msgs.msg import RigidBodies, RigidBody
from optitrack_handeye.tracking import Tracking
from optitrack_handeye.detector import detector_parameters

class Sink:
    def __init__(self): self.messages=[]
    def sendTransform(self,t): self.messages.append(t)

def tracker():
    t=Tracking.__new__(Tracking)
    t.cfg={'marker_id':6,'marker_length':0.056,'rigid_body_id':'2'}
    t.dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    t.detector_parameters=detector_parameters()
    t.bridge=CvBridge(); t.tf=Sink(); t.camera=None; t.world=None
    t.marker='test_aruco_6'; t.probe='test_probe_2'; t.image_count=0
    t.info=CameraInfo(width=640,height=480,distortion_model='plumb_bob')
    t.info.header.frame_id='observed_optical_frame'
    t.info.k=[800.,0.,320.,0.,800.,240.,0.,0.,1.]
    t.info.d=[0.]*5
    return t

def image(t,marker_id):
    frame=np.full((480,640),255,np.uint8)
    frame[160:320,240:400]=cv2.aruco.drawMarker(t.dictionary,marker_id,160)
    msg=t.bridge.cv2_to_imgmsg(frame,encoding='mono8')
    msg.header.frame_id=t.info.header.frame_id
    msg.header.stamp.sec=123
    return msg

def test_marker_size_frame_and_stamp():
    t=tracker(); t.image(image(t,6))
    assert len(t.tf.messages)==1
    pose=t.tf.messages[0]
    assert pose.header.frame_id=='observed_optical_frame'
    assert pose.header.stamp.sec==123
    # Subpixel corners recover pixel edges, spanning the full 160-pixel square.
    assert abs(pose.transform.translation.z - 800*0.056/160)<0.001
    assert t.camera=='observed_optical_frame'

def test_wrong_marker_and_incompatible_info_ignored():
    t=tracker(); t.image(image(t,7)); assert not t.tf.messages
    msg=image(t,6); msg.header.frame_id='wrong_frame'
    t.image(msg); assert not t.tf.messages

def test_probe_filter_and_timestamp():
    t=tracker(); msg=RigidBodies(); msg.header.frame_id='live_map'; msg.header.stamp.sec=456
    wrong=RigidBody(rigid_body_name='1'); right=RigidBody(rigid_body_name='2')
    right.pose.orientation.w=1.; right.pose.position.x=0.123
    msg.rigidbodies=[wrong,right]; t.bodies(msg)
    assert len(t.tf.messages)==1
    assert t.world=='live_map'
    assert t.tf.messages[0].header.stamp.sec==456
    assert t.tf.messages[0].transform.translation.x==0.123


def test_4x4_marker_2_at_130mm():
    t=tracker()
    t.cfg.update(marker_id=2, marker_length=0.13)
    t.dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    t.image(image(t,2))
    assert len(t.tf.messages)==1
    assert abs(t.tf.messages[0].transform.translation.z - 800*0.13/160)<0.001
    assert t.camera=='observed_optical_frame'


@pytest.mark.parametrize('side', [60, 180, 600])
def test_fhd_marker_with_perspective_and_illumination_gradient(side):
    t=tracker()
    t.cfg.update(marker_id=2, marker_length=.13)
    t.dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker=cv2.aruco.drawMarker(t.dictionary,2,side)
    src=np.float32([[0,0],[side-1,0],[side-1,side-1],[0,side-1]])
    dst=np.float32([[600,200],[600+side,210],[600+.85*side,200+side],[610,200+.9*side]])
    frame=cv2.warpPerspective(marker,cv2.getPerspectiveTransform(src,dst),(1920,1080),borderValue=255)
    frame=(frame*np.linspace(.4,1.,1920)[None,:]).astype(np.uint8)
    frame=cv2.GaussianBlur(frame,(3,3),.6)
    t.info.width=1920;t.info.height=1080
    t.info.k=[1300.,0.,960.,0.,1300.,540.,0.,0.,1.]
    msg=t.bridge.cv2_to_imgmsg(frame,encoding='mono8')
    msg.header.frame_id=t.info.header.frame_id
    t.image(msg)
    assert len(t.tf.messages)==1
    assert t.tf.messages[0].transform.translation.z>0


@pytest.mark.parametrize('maximum,step', [(2,10),(24,10),(53,0),(53,3)])
def test_invalid_detector_windows_rejected(maximum,step):
    with pytest.raises(ValueError):detector_parameters(maximum,step)


def test_ir_uses_rectified_projection_and_ir_frame():
    t = tracker()
    t.sensor = 'ir'
    t.info.header.frame_id = 'd435_infra1_optical_frame'
    t.info.p = [800.,0.,320.,0.,0.,800.,240.,0.,0.,0.,1.,0.]
    # Deliberately incompatible raw intrinsics/distortion: rectified IR uses P.
    t.info.k = [400.,0.,320.,0.,400.,240.,0.,0.,1.]
    t.info.d = [.2,.1,0.,0.,0.]
    t.image(image(t,6))
    pose = t.tf.messages[0]
    assert pose.header.frame_id == 'd435_infra1_optical_frame'
    assert abs(pose.transform.translation.z - 800*0.056/160) < .001
    t.tf.messages.clear()
    t.info.p = [0.]*12
    t.image(image(t,6))
    assert not t.tf.messages


@pytest.mark.parametrize('sensor,stream,suffix', [('rgb','color','image_raw'), ('ir','infra1','image_rect_raw')])
def test_discovery_selects_matching_stream(sensor,stream,suffix):
    t = tracker()
    t.sensor = sensor
    t.model = 'd435'
    t.subs = {}
    t.cfg.update(image_topic='', camera_info_topic='', rigid_bodies_topic='')
    topics = [(f'/realsense/d435/{s}/{tail}', [typ])
              for s, image_tail in [('color','image_raw'), ('infra1','image_rect_raw'), ('infra2','image_rect_raw')]
              for tail, typ in [(image_tail,'sensor_msgs/msg/Image'), ('camera_info','sensor_msgs/msg/CameraInfo')]]
    t.get_topic_names_and_types = lambda: topics
    from unittest.mock import Mock
    t.get_logger = lambda: Mock()
    t.create_subscription = Mock(side_effect=lambda cls,topic,*args: topic)
    t.discover()
    assert t.subs['image_topic'] == f'/realsense/d435/{stream}/{suffix}'
    assert t.subs['camera_info_topic'] == f'/realsense/d435/{stream}/camera_info'


def test_ir_starts_separate_calibration_without_rgb_binding():
    from unittest.mock import Mock, patch
    t = tracker()
    t.sensor = 'ir'; t.model = 'd435'
    t.calibration_name = 'd435_optitrack_probe2_ir'
    t.world = 'map'; t.camera = 'd435_infra1_optical_frame'
    t.children = []; t.binding = None
    t.cfg.update(camera_serial='123', gui=False)
    t.get_logger = lambda: Mock()
    with patch('optitrack_handeye.tracking.subprocess.Popen') as popen:
        t.start_calibrator()
        args = popen.call_args.args[0]
    assert 'name:=d435_optitrack_probe2_ir' in args
    assert 'tracking_base_frame:=d435_infra1_optical_frame' in args
    t.sync_calibrations()  # Must not promote an IR result through the RGB path.
