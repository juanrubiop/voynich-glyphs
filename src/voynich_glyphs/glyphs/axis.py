"""Reading coordinate of a word (L5): the position of a pixel along the direction the text is read.

- paragraph text: the direction of the word's text line (slope of the fitted line band); if the line is steeper
  than ``max_paragraph_angle_deg`` (curved or rotated lines) both directions along it are tried. Without a line
  fit, x. (The word's own ink axis is not used here: tall gallows make short words vertically elongated.)
- circular text (locus type C): angle around the ring's centre times the ring radius (arc length), increasing
  clockwise as seen for Cc and anticlockwise for Ca. Rings are fitted per locus to the centres of its words;
- radial text (R): distance from the page's ring centre, increasing outwards (Ro) or inwards (Ri);
- labels and anything else: the ink's principal axis, both directions tried.

Opt-in layout cues can also supply a reading direction: a common centre for short concentric
paragraph arcs, the clockwise tangent for zodiac labels, x for a field of upright star labels,
inward directions for labels on a named ring and a measured orientation for rotated text blocks.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import numpy as np

from voynich_glyphs.glyphs.segment import principal_axis
from voynich_glyphs.rings import fit_circle, rings  # noqa: F401 (public helpers)

Proj = Callable[[np.ndarray, np.ndarray], np.ndarray]   # region (xs, ys) -> reading coordinate


@dataclass
class Reading:
    proj: Proj
    tangent: tuple[float, float]   # reading direction at the word's centre (unit vector, image coordinates)
    mode: str


def _fit_arc_loci(loci: dict, p: dict) -> dict:
    """Fit one centre to short arcs of different radii using each locus's ordered chord.

    The centre lies on the perpendicular bisector of each chord. Require both a well-conditioned
    intersection and support for a common circulation direction before using the fitted centre.
    """
    chords = {}
    for locus, pts in loci.items():
        delta = pts[-1] - pts[0]
        length = np.linalg.norm(delta)
        if length > 0:
            chords[locus] = (delta / length, (pts[0] + pts[-1]) / 2)
    if len(chords) < p["min_chords"]:
        return {}
    direction, mid = map(np.array, zip(*chords.values()))
    centre, _, _, singular = np.linalg.lstsq(direction, (direction * mid).sum(axis=1), rcond=None)
    if singular[-1] < p["min_direction_ratio"] * singular[0]:
        return {}
    radius = mid - centre
    distance = np.linalg.norm(radius, axis=1)
    # Dot product of the ordered chord with the clockwise tangent at its midpoint.
    cross = radius[:, 0] * direction[:, 1] - radius[:, 1] * direction[:, 0]
    cosine = np.divide(cross, distance, out=np.zeros_like(cross), where=distance > 0)
    sign = np.sign(np.median(cosine))
    supported = sign * cosine >= p["min_tangent_cosine"]
    if np.mean(supported) < p["min_support_fraction"]:
        return {}
    accepted = {locus for locus, ok in zip(chords, supported) if ok}
    radii = {locus: np.linalg.norm(pts - centre, axis=1) for locus, pts in loci.items()}
    # A single box gives no chord. Interpolate only inside the radii spanned by the accepted arcs.
    measured = np.concatenate([radii[locus] for locus in accepted])
    return {locus: (*centre, float(np.median(r)), sign) for locus, r in radii.items()
            if locus in accepted or (len(r) == 1 and measured.min() <= r[0] <= measured.max())}


def arc_loci(words: list[dict], p: dict | None) -> dict:
    """Per (folio, locus) fitted centre, radius and reading sign for configured short arcs."""
    if not p:
        return {}
    by_page = defaultdict(lambda: defaultdict(list))
    for w in words:
        if w["locus_type"] in p["types"] and w["line_id"]:
            by_page[w["folio"], w["locus_type"]][w["line_id"]].append(w)
    result = {}
    for (folio, _), groups in by_page.items():
        loci = {line: np.array([(w["box_x"] + w["box_w"] / 2, w["box_y"] + w["box_h"] / 2)
                                for w in sorted(ws, key=lambda w: w["order_in_line"] if "box_source" in w
                                                else w["box_index"])])
                for line, ws in groups.items()}
        for line, arc in _fit_arc_loci(loci, p).items():
            result[folio, line] = arc
    return result


def horizontal_label_fields(words: list[dict], p: dict | None) -> set:
    """Pages and label types with sufficiently many predominantly wide registered word boxes."""
    if not p:
        return set()
    wide = defaultdict(list)
    for w in words:
        if w["locus_type"] in p["types"] and w["box_h"] > 0:
            wide[w["folio"], w["locus_type"]].append(w["box_w"] >= p["min_box_aspect"] * w["box_h"])
    return {key for key, votes in wide.items()
            if len(votes) >= p["min_words"] and np.mean(votes) >= p["min_wide_fraction"]}


def inward_label_centres(circles: dict, groups: dict) -> dict:
    """Resolve named inward-reading spokes to the fit of their own diagram on a shared page."""
    centres = {}
    for folio, ranges in groups.items():
        for group in ranges:
            circle = circles.get((folio, f"{folio}.{group['ring_locus']}"))
            if circle is not None:
                first, last = group["label_loci"]
                for number in range(first, last + 1):
                    centres[folio, f"{folio}.{number}"] = circle[:2]
    return centres


def upright_axes(groups: dict) -> dict:
    """Map a measured clockwise rotation to the left-to-right reading axis in the original S1 scan."""
    axes = {}
    for folio, ranges in groups.items():
        for group in ranges:
            theta = np.radians(-group["rotate_clockwise_deg"])
            axis = (float(np.cos(theta)), float(np.sin(theta)))
            first, last = group["loci"]
            axes.update({(folio, f"{folio}.{num}"): axis for num in range(first, last + 1)})
    return axes


def candidates(word: dict, mask: np.ndarray, x0: int, y0: int, circ: dict, centres: dict, p: dict,
               line_slope: float | None = None, arc: tuple | None = None,
               horizontal_labels: bool = False, inward_centre: tuple | None = None,
               upright_axis: tuple | None = None) -> list[Reading]:
    if upright_axis is not None:
        dx, dy = upright_axis
        return [Reading(lambda x, y: x * dx + y * dy, upright_axis, "rotated_block")]
    lt = word["locus_type"] or "P0"
    gen = lt[0]
    ys, xs = np.nonzero(mask)
    mx, my = (float(xs.mean()) + x0, float(ys.mean()) + y0) if len(xs) else (x0, y0)
    if arc is not None or (gen == "C" and (word["folio"], word["line_id"]) in circ):
        if arc is None:
            cx, cy, r = circ[(word["folio"], word["line_id"])]
            sign = -1.0 if lt == "Ca" else 1.0
            mode = "circle_cw" if sign > 0 else "circle_ccw"
        else:
            cx, cy, r, sign = arc
            mode = "arc_cw" if sign > 0 else "arc_ccw"
        phi0 = np.arctan2(my - cy, mx - cx)

        def proj(x, y, cx=cx, cy=cy, r=r, phi0=phi0, sign=sign):
            d = np.arctan2(y + y0 - cy, x + x0 - cx) - phi0
            return sign * r * ((d + np.pi) % (2 * np.pi) - np.pi)
        t = (-np.sin(phi0) * sign, np.cos(phi0) * sign)
        return [Reading(proj, (float(t[0]), float(t[1])), mode)]
    if lt in p.get("tangent_label_types", ()) and word["folio"] in centres:
        cx, cy = centres[word["folio"]]
        r = np.hypot(mx - cx, my - cy)
        if r > 0:
            dx, dy = (cy - my) / r, (mx - cx) / r
            return [Reading(lambda x, y: x * dx + y * dy, (dx, dy), "label_tangent_cw")]
    if horizontal_labels:
        return [Reading(lambda x, y: x.astype(float), (1.0, 0.0), "label_x")]
    if inward_centre is not None or (gen == "R" and word["folio"] in centres):
        cx, cy = inward_centre if inward_centre is not None else centres[word["folio"]]
        sign = -1.0 if inward_centre is not None or lt == "Ri" else 1.0

        def proj(x, y, cx=cx, cy=cy, sign=sign):
            return sign * np.hypot(x + x0 - cx, y + y0 - cy)
        d = np.array([mx - cx, my - cy]) / max(np.hypot(mx - cx, my - cy), 1e-9) * sign
        return [Reading(proj, (float(d[0]), float(d[1])), "radial_out" if sign > 0 else "radial_in")]
    if gen == "P":
        if line_slope is None:
            return [Reading(lambda x, y: x.astype(float), (1.0, 0.0), "x")]
        n = np.hypot(1.0, line_slope)
        ax = (1.0 / n, line_slope / n)
        if np.degrees(np.arctan(abs(line_slope))) <= p["max_paragraph_angle_deg"]:
            return [Reading(lambda x, y, a=ax: x * a[0] + y * a[1], ax, "line")]
    else:
        ax = principal_axis(mask, p["min_elongation"])
    out = []
    for s in (1.0, -1.0):
        a = (s * ax[0], s * ax[1])
        out.append(Reading(lambda x, y, a=a: x * a[0] + y * a[1], a, "axis" if s > 0 else "axis_reversed"))
    return out
