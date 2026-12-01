import cv2
import numpy as np
import pytest
from optitrack_handeye.ir_processing import filter_ir
from optitrack_handeye.detector import detector_parameters


def test_full_resolution_dots_reduced_and_corners_retained():
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    clean=np.full((720,1280),220,np.uint8)
    clean[260:460,540:740]=cv2.aruco.drawMarker(dictionary,2,200)
    assert np.array_equal(filter_ir(clean,3),clean)
    noisy=clean.copy()
    rng=np.random.default_rng(42)
    rows=rng.integers(0,720,10000);cols=rng.integers(0,1280,10000)
    noisy[rows,cols]=255
    filtered=filter_ir(noisy,3)
    assert filtered.shape==clean.shape and filtered.dtype==clean.dtype
    assert np.mean(np.abs(filtered.astype(float)-clean)) < np.mean(np.abs(noisy.astype(float)-clean))
    params=detector_parameters()
    corners,ids,_=cv2.aruco.detectMarkers(filtered,dictionary,parameters=params)
    expected,expected_ids,_=cv2.aruco.detectMarkers(clean,dictionary,parameters=params)
    assert ids.flatten().tolist()==expected_ids.flatten().tolist()==[2]
    assert np.max(np.abs(corners[0]-expected[0])) < .5
    assert np.array_equal(filter_ir(noisy,0),noisy)
    assert np.array_equal(noisy[rows,cols],np.full(len(rows),255))


@pytest.mark.parametrize('kernel',[1,2,4,7,-1])
def test_unsupported_filter_rejected(kernel):
    with pytest.raises(ValueError,match='ir_median_kernel'):
        filter_ir(np.zeros((10,10),np.uint8),kernel)


def test_real_ir_marker_with_nearby_support_border():
    from pathlib import Path
    image=cv2.imread(str(Path(__file__).parent/'data/ir_marker2_with_support_border.png'),0)
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for frame in (image,filter_ir(image,3)):
        corners,ids,_=cv2.aruco.detectMarkers(frame,dictionary,parameters=detector_parameters())
        assert ids is not None and ids.flatten().tolist()==[2]
        assert cv2.contourArea(corners[0])>50000
