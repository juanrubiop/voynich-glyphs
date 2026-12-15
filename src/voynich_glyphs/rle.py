"""COCO-style run-length encoding of binary masks (SPEC section 6).

Counts run over the mask in column-major (Fortran) order and alternate zeros and ones, starting with zeros
(a leading 0 when the first pixel is set), as in pycocotools' uncompressed RLE.
"""

from __future__ import annotations

import numpy as np


def encode(mask: np.ndarray) -> list[int]:
    flat = np.asarray(mask, bool).ravel(order="F")
    if flat.size == 0:
        return []
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.r_[0, change, flat.size]
    counts = np.diff(bounds).tolist()
    if flat[0]:
        counts = [0] + counts
    return [int(c) for c in counts]


def decode(counts: list[int], shape: tuple[int, int]) -> np.ndarray:
    flat = np.zeros(shape[0] * shape[1], bool)
    pos, val = 0, False
    for c in counts:
        if val:
            flat[pos:pos + c] = True
        pos += c
        val = not val
    if pos != flat.size:
        raise ValueError(f"RLE covers {pos} pixels, mask has {flat.size}")
    return flat.reshape(shape, order="F")


def area(counts: list[int]) -> int:
    return int(sum(counts[1::2]))
