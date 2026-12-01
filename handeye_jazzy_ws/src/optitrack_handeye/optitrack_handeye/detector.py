"""Explicit ArUco settings for full-resolution camera calibration."""
import cv2


def detector_parameters(window_max=53, window_step=10, refine=True, min_marker_distance_rate=0.03):
    if window_max < 3 or window_max % 2 == 0:
        raise ValueError('aruco_thresh_window_max must be odd and >= 3')
    if window_step < 2 or window_step % 2:
        raise ValueError('aruco_thresh_window_step must be positive and even')
    if not 0 < min_marker_distance_rate <= 1:
        raise ValueError('aruco_min_marker_distance_rate must be in (0, 1]')
    parameters = cv2.aruco.DetectorParameters_create()
    parameters.minMarkerDistanceRate = min_marker_distance_rate
    parameters.adaptiveThreshWinSizeMin = 3
    parameters.adaptiveThreshWinSizeMax = window_max
    parameters.adaptiveThreshWinSizeStep = window_step
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX if refine else cv2.aruco.CORNER_REFINE_NONE
    return parameters
