"""Passive presentation-attack check on single frames (optional, since 11.0).

The network is AENet (ResNet-18) as published by the authors of the CelebA-Spoof dataset
with their test code; the weights are theirs, unchanged, converted to ONNX by
`tools/convert_aenet.py` and run through OpenCV's DNN module. Nothing was trained for
this project. The model file is licensed by its authors for non-commercial research and
education only (see `biolock/models/README.md`); without the file the check is simply
not available and the application works as before.

The network looks at one colour crop of the face and returns the probability that it
shows a reproduction (a print, a screen, a mask) rather than a live face.
"""

import os

import cv2
import numpy as np

from .deep import models_dir

MODEL = 'antispoof_aenet.onnx'
SIZE = 224


def available():
    return os.path.isfile(os.path.join(models_dir(), MODEL))


def face_crop(frame, box):
    """The part of the BGR frame inside the face box (x, y, w, h), clipped to the frame; None if empty.
    The network was trained on tight detector boxes, so no margin is added."""
    x, y, w, h = [int(round(float(v))) for v in box[:4]]
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return frame[y0:y1, x0:x1]


class SpoofDetector:
    def __init__(self):
        if not available():
            raise FileNotFoundError('The anti-spoofing model is missing from biolock/models.')
        with open(os.path.join(models_dir(), MODEL), 'rb') as f:    # read by Python: non-ASCII paths work
            self._net = cv2.dnn.readNetFromONNX(np.frombuffer(f.read(), np.uint8))

    def score(self, crop):
        """Probability (0-1) that the BGR face crop shows a reproduction instead of a live face."""
        return float(self.scores([crop])[0])

    def scores(self, crops):
        blob = cv2.dnn.blobFromImages([np.ascontiguousarray(c) for c in crops], 1.0 / 255.0, (SIZE, SIZE),
                                      (0, 0, 0), swapRB=True, crop=False)
        self._net.setInput(blob)
        z = self._net.forward().astype(np.float64)
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e[:, 1] / e.sum(axis=1)
