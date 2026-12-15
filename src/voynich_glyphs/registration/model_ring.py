"""Present a clockwise inscription as overlapping horizontal strips and map detections back to S1."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from voynich_glyphs.registration.model_geometry import Box, Tile


@dataclass(frozen=True)
class RingView:
    cx: float
    cy: float
    inner: int
    outer: int
    start: float          # radians from the S1 positive x axis
    parts: int
    overlap: int          # additional strip pixels on EACH end
    gap: int              # vertical gutter in the model image

    @classmethod
    def from_config(cls, ring: dict, layout: dict, region: Tile) -> RingView:
        cx, cy = ring["center_px"]
        inner, outer = ring["inner_radius_px"], ring["outer_radius_px"]
        view = cls(cx, cy, inner, outer, math.radians(ring["start_clock_deg"] - 90),
                   layout["parts"], layout["overlap_px"], layout["gap_px"])
        x0, y0, x1, y1 = region
        if not (0 < inner < outer and view.parts > 0 and view.overlap >= 0 and view.gap >= 0
                and x0 <= cx - outer and cx + outer <= x1 and y0 <= cy - outer and cy + outer <= y1):
            raise ValueError(f"invalid ring or ring outside the configured page region: {ring}")
        return view

    @property
    def body_width(self) -> int:
        return math.ceil(math.pi * (self.outer + self.inner) / self.parts)

    @property
    def height(self) -> int:
        return self.outer - self.inner

    def angle(self, row, x):
        return self.start + (row + (x - self.overlap) / self.body_width) * math.tau / self.parts

    def render(self, rgb: np.ndarray) -> np.ndarray:
        width = self.body_width + 2 * self.overlap
        pitch = self.height + self.gap
        out = np.full((self.parts * pitch - self.gap, width, 3), 255, np.uint8)
        # Sample at pixel centres. S1 boxes and annular radii use continuous pixel-corner coordinates.
        radius = self.outer - np.arange(self.height)[:, None] - 0.5
        for row in range(self.parts):
            theta = self.angle(row, np.arange(width) + 0.5)
            mx = (self.cx + radius * np.cos(theta) - 0.5).astype(np.float32)
            my = (self.cy + radius * np.sin(theta) - 0.5).astype(np.float32)
            out[row * pitch:row * pitch + self.height] = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR)
        return out

    def s1_box(self, local: Box) -> Box | None:
        """Envelope the sector, including any cardinal extrema between its corners."""
        left, top, right, bottom = local
        pitch = self.height + self.gap
        row = math.floor(top / pitch)
        y = row * pitch
        if not (0 <= row < self.parts and y <= top < bottom <= y + self.height
                and 0 <= left < right <= self.body_width + 2 * self.overlap):
            return None
        a, b = self.angle(row, left), self.angle(row, right)
        quarter = math.pi / 2
        angles = [a, b, *(i * quarter for i in range(math.ceil(a / quarter), math.floor(b / quarter) + 1))]
        radii = [self.outer - (top - y), self.outer - (bottom - y)]
        xs = [self.cx + r * math.cos(angle) for angle in angles for r in radii]
        ys = [self.cy + r * math.sin(angle) for angle in angles for r in radii]
        return min(xs), min(ys), max(xs), max(ys)
