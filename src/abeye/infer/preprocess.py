"""Colony cropping + preprocessing at inference time; must match training exactly.

Training (data/crops.py): square around the box center + pad fraction of background -> bilinear resize to size -> saved as JPEG
                     -> normalized with ImageNet mean/std when loaded for training.
Inference does the same here (just without saving to JPEG). Preprocessing that differs between training and inference is a common cause of accuracy drops after deployment.
"""
import numpy as np
from PIL import Image

from ..data.crops import square_crop_box
from ..nets import MEAN, STD

_MEAN = np.array(MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
_STD = np.array(STD, dtype=np.float32).reshape(1, 3, 1, 1)


def crops_to_array(img, boxes_xyxy, size, pad):
    """img: original PIL image; boxes_xyxy: (N,4) in original image coordinates. Returns (N,3,size,size) float32."""
    arr = np.zeros((len(boxes_xyxy), 3, size, size), dtype=np.float32)
    for i, b in enumerate(boxes_xyxy):
        crop = img.crop(square_crop_box(b, pad, img.width, img.height))
        crop = crop.resize((size, size), Image.BILINEAR)
        arr[i] = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (arr - _MEAN) / _STD
