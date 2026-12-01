"""Local camera preview. Rendering never changes calibration image coordinates."""
import os
import time
import cv2
import numpy as np


def annotate(frame, corners, ids, pose=None):
    output = frame.copy()
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(output, corners, ids)
    if pose is not None:
        k, d, rv, tv, length = pose
        cv2.drawFrameAxes(output, k, d, rv, tv, length / 2)
    return output


class Preview:
    def __init__(self, model, logger, marker_id=6, marker_length=0.056, dictionary='DICT_6X6_250'):
        self.title = f"{model.upper()} - ArUco {marker_id} ({marker_length*1000:g} mm, {dictionary})"
        self.logger = logger
        self.enabled = bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')
                            or os.environ.get('QT_QPA_PLATFORM') == 'offscreen')
        self.frame = np.zeros((540, 960, 3), dtype=np.uint8)
        self.status = 'Waiting for camera images'
        self.last_frame = None
        if not self.enabled:
            logger.warning('No graphical display: camera preview disabled. Use preview:=false for headless operation.')
            return
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.title, 960, 540)

    def update(self, frame, corners, ids, status, pose=None):
        if not self.enabled: return
        self.frame = annotate(frame, corners, ids, pose)
        self.status = status
        self.last_frame = time.monotonic()

    def show(self):
        if not self.enabled: return
        frame = self.frame.copy()
        status = self.status
        if self.last_frame is not None and time.monotonic() - self.last_frame > 2:
            status = 'STALE IMAGE - no new camera frames'
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 42), (0, 0, 0), -1)
        cv2.putText(frame, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 255, 255), 2)
        cv2.imshow(self.title, frame)
        key = cv2.waitKey(1) & 0xff
        if key in (27, ord('q')) or cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
            self.close()

    def close(self):
        if self.enabled:
            cv2.destroyWindow(self.title)
            self.enabled = False
