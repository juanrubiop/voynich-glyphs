"""Rotate a diagram sector for reading and return its word envelopes in S1 pixel corners."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from voynich_glyphs.registration.model_geometry import Box, Tile, to_page


def _corners(box: Box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


@dataclass
class RotatedView:
    tile: Tile
    matrix: np.ndarray
    size: tuple[int, int]

    @classmethod
    def from_degrees(cls, tile: Tile, clockwise: float) -> RotatedView:
        x0, y0, x1, y1 = tile
        matrix = cv2.getRotationMatrix2D((0., 0.), -clockwise, 1.)
        if clockwise % 90 == 0:
            matrix[:, :2] = np.rint(matrix[:, :2])
        corners = _corners((0, 0, x1 - x0, y1 - y0)) @ matrix[:, :2].T
        matrix[:, 2] = -corners.min(axis=0)
        size = np.ceil(np.ptp(corners, axis=0)).astype(int)
        return cls(tile, matrix, tuple(size))

    def render(self, rgb: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = self.tile
        # OpenCV samples integer pixel centres, while the bounds and inverse use pixel corners.
        transform = self.matrix.copy()
        transform[:, 2] += transform[:, :2].sum(axis=1) / 2 - 0.5
        return cv2.warpAffine(rgb[y0:y1, x0:x1], transform, self.size, flags=cv2.INTER_LINEAR,
                              borderValue=(255, 255, 255))

    def s1_box(self, local: Box) -> Box | None:
        corners = (_corners(local) - self.matrix[:, 2]) @ self.matrix[:, :2]
        bounds = (*corners.min(axis=0), *corners.max(axis=0))
        return to_page(self.tile, bounds)
