"""Ink proxy used only for registration (not the L3 ink layer).

Brown ink is dark in the green channel while green paint stays relatively light there, and a black-hat
transform keeps thin dark strokes while suppressing broad painted areas. The proxy is the black-hat
response relative to the local background, in [0, 1].
"""

from __future__ import annotations

import cv2
import numpy as np


def odd(n: float) -> int:
    k = max(1, int(round(n)))
    return k if k % 2 else k + 1


def downsample(img: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (w // factor, h // factor), interpolation=cv2.INTER_AREA)


def ink_proxy(rgb: np.ndarray, channel: int, kernel_px: float, factor: int) -> np.ndarray:
    """Ink proxy at 1/``factor`` resolution; ``kernel_px`` is given in S1 pixels."""
    g = downsample(rgb[:, :, channel], factor).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(kernel_px / factor),) * 2)
    closed = cv2.morphologyEx(g, cv2.MORPH_CLOSE, k)
    return np.clip((closed - g) / np.maximum(closed, 1.0), 0.0, 1.0)
