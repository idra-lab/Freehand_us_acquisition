import cv2
import numpy as np
from optitrack_handeye.preview import annotate


def test_annotation_draws_border_without_mutating_input():
    frame=np.full((240,320,3),255,np.uint8)
    corners=[np.array([[[80,60],[160,60],[160,140],[80,140]]],dtype=np.float32)]
    out=annotate(frame,corners,np.array([[6]],dtype=np.int32))
    assert np.all(frame==255)
    assert np.any(out != frame)
    assert out.shape==frame.shape


def test_no_marker_keeps_camera_view():
    frame=np.full((240,320,3),80,np.uint8)
    assert np.array_equal(annotate(frame,[],None),frame)


def test_pose_axes_are_drawn():
    frame=np.full((240,320,3),255,np.uint8)
    k=np.array([[300.,0,160],[0,300.,120],[0,0,1.]])
    out=annotate(frame,[],None,(k,np.zeros(5),np.zeros(3),np.array([0.,0.,0.3]),0.056))
    assert np.any(out != frame)
