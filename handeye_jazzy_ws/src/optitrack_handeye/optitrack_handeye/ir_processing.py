"""Suppress isolated bright IR speckles without resizing or temporal averaging."""
import cv2
import numpy as np


def validate_ir_filter(kernel):
    if kernel not in (0, 3, 5):
        raise ValueError('ir_median_kernel must be 0 (off), 3 or 5')


def filter_ir(gray, kernel=3):
    validate_ir_filter(kernel)
    if not kernel:
        return gray
    # A global median can round marker corners. Replace only bright outliers
    # with >=75% substantially darker neighbours; retain ordinary edges/corners.
    radius=kernel//2
    padded=cv2.copyMakeBorder(gray,radius,radius,radius,radius,cv2.BORDER_REPLICATE)
    threshold=gray.astype(np.int16)-30
    darker=np.zeros(gray.shape,np.uint8)
    height,width=gray.shape
    for y in range(kernel):
        for x in range(kernel):
            if x==radius and y==radius:
                continue
            darker += padded[y:y+height,x:x+width] < threshold
    isolated=darker >= int(np.ceil(.75*(kernel*kernel-1)))
    output=gray.copy()
    median=cv2.medianBlur(gray,kernel)
    output[isolated]=median[isolated]
    return output
