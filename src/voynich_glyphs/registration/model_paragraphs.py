"""Find candidate transcription lines for native-resolution model crops on paragraph pages."""

from __future__ import annotations

import logging
from itertools import groupby

from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from voynich_glyphs.registration.ink import ink_proxy
from voynich_glyphs.registration.model_geometry import tiles

log = logging.getLogger(__name__)


def paragraph_tiles(rgb, folio, words, region, cfg):
    """Use horizontal ink-density peaks for line hints only when their count fits the transcription."""
    if not words or not all(word.locus_type.startswith("P") for word in words):
        return None
    groups = [list(group) for _, group in groupby(words, key=lambda word: word.locus_id)]
    p = cfg["model_boxes"]["paragraphs"]
    height, width = rgb.shape[:2]
    a, b, c, d = p["focus"].get(folio, p["default_focus"])
    left, top, right, bottom = region
    x0, x1 = max(left, round(a * width)), min(right, round(c * width))
    y0, y1 = max(top, round(b * height)), min(bottom, round(d * height))
    if x0 >= x1 or y0 >= y1:
        return None
    ip = cfg["registration"]["ink_proxy"]
    ink = ink_proxy(rgb[y0:y1, x0:x1], ip["channel"], ip["blackhat_kernel_px"], factor=1)
    density = gaussian_filter1d(ink.mean(axis=1), p["smoothing_sigma_px"])
    peaks, _ = find_peaks(density, distance=p["min_separation_px"], prominence=p["min_peak_prominence"])
    if len(peaks) != len(groups):
        log.info("%s: %d density peaks for %d paragraph loci; using page tiles", folio, len(peaks), len(groups))
        return None
    peaks = peaks + y0
    result = []
    for i in range(0, len(groups), p["line_group"]):
        batch = groups[i:i + p["line_group"]]
        band_top = max(top, int(peaks[i]) - p["context_px"])
        band_bottom = min(bottom, int(peaks[i + len(batch) - 1]) + p["context_px"])
        crop_height = band_bottom - band_top
        for start, _, end, _ in tiles(right - left, crop_height, p["max_width_px"], crop_height,
                                      p["overlap_x"], 0):
            tile = (left + start, band_top, left + end, band_bottom)
            hints = ", ".join(f"{line[0].locus_id} near y={peaks[i + j] - band_top}"
                              for j, line in enumerate(batch))
            result.append((tile, [w for line in batch for w in line],
                           f"Approximate line body positions in crop pixels: {hints}."))
    return result
