"""S2-to-S1 registration (SPEC section 5, L1).

Per page, one reference raw band is registered to S1: SIFT matches and a robust homography, then a smooth
residual field measured by phase correlation on tiles (thin-plate spline through the tile shifts). Every
other S2 image of the page is registered to the reference band with an affine transform (same sensor):
raw bands by ECC on gradient images, processed and true-colour images by SIFT. An S2 point maps to S1 as

    p_s1 = H(A(p)) + field(H(A(p)))

with A the image-to-reference affine, H the homography and field the residual spline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
import tifffile
from PIL import Image
from scipy.interpolate import RBFInterpolator

from voynich_glyphs.registration.ink import downsample, ink_proxy

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- loading


def load_gray(path, percentiles: tuple[float, float]) -> np.ndarray:
    """Any S2 image as a float32 2-D array in [0, 1]: 16-bit bands are stretched between the given
    percentiles; colour images become luminance; channel-planar arrays are transposed."""
    p = str(path)
    if p.lower().endswith((".tif", ".tiff")):
        a = tifffile.imread(p)
    else:
        with Image.open(p) as im:
            a = np.asarray(im)
    if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[-1] not in (3, 4):
        a = np.moveaxis(a, 0, -1)
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    a = a.astype(np.float32)
    if a.ndim == 3:
        a = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2GRAY)
    lo, hi = np.percentile(a[::4, ::4], percentiles)
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def lowres_to_full(f: int) -> np.ndarray:
    """3x3 map from pixel-centre coordinates at 1/f (area downsampling) to full resolution:
    x_full = f * x_low + (f - 1) / 2."""
    o = (f - 1) / 2.0
    return np.array([[f, 0, o], [0, f, o], [0, 0, 1]], float)


def to_u8(a: np.ndarray) -> np.ndarray:
    return (np.clip(a, 0, 1) * 255).astype(np.uint8)


# ---------------------------------------------------------------- feature matching


@dataclass
class Match:
    model: np.ndarray     # 3x3 (homography or affine in homogeneous form), source px -> target px
    n_matches: int
    n_inliers: int


def sift_match(src: np.ndarray, dst: np.ndarray, f_src: int, f_dst: int, p: dict, affine: bool) -> Match:
    """Robust homography (or affine) from full-resolution ``src`` to ``dst`` pixel coordinates, estimated
    on 1/f downsampled, contrast-equalised copies."""
    clahe = cv2.createCLAHE(p["clahe_clip"], (p["clahe_tiles"],) * 2)
    a = clahe.apply(to_u8(downsample(src, f_src)))
    b = clahe.apply(to_u8(downsample(dst, f_dst)))
    sift = cv2.SIFT_create(nfeatures=p["nfeatures"])
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None:
        raise ValueError("no SIFT features")
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, n in (x for x in knn if len(x) == 2) if m.distance < p["ratio"] * n.distance]
    if len(good) < p["min_inliers"]:
        raise ValueError(f"only {len(good)} SIFT matches")
    pa = np.float32([ka[g.queryIdx].pt for g in good]) * f_src + (f_src - 1) / 2.0
    pb = np.float32([kb[g.trainIdx].pt for g in good]) * f_dst + (f_dst - 1) / 2.0
    thr = p["ransac_px"]
    if affine:
        m, inl = cv2.estimateAffine2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=thr,
                                      maxIters=p["ransac_iters"], confidence=p["ransac_confidence"])
        model = np.vstack([m, [0, 0, 1]]) if m is not None else None
    else:
        model, inl = cv2.findHomography(pa, pb, cv2.USAC_MAGSAC, thr, maxIters=p["ransac_iters"],
                                        confidence=p["ransac_confidence"])
    if model is None or int(inl.sum()) < p["min_inliers"]:
        raise ValueError("no robust model")
    return Match(model.astype(np.float64), len(good), int(inl.sum()))


def apply_h(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, float)
    q = np.c_[pts, np.ones(len(pts))] @ h.T
    return q[:, :2] / q[:, 2:3]


# ---------------------------------------------------------------- residual field


@dataclass
class Residual:
    points: np.ndarray    # (n, 2) tile centres, S1 px
    shifts: np.ndarray    # (n, 2) measured shift (S1 position minus homography position)
    response: np.ndarray  # phase-correlation response per tile
    used: np.ndarray      # bool: kept for the spline
    smoothing: float
    cv_median: float      # 5-fold cross-validated prediction error of the spline, S1 px (proxy)
    cv_p90: float
    raw_median: float     # median |shift| before the field

    def spline(self) -> RBFInterpolator | None:
        if self.used.sum() < 3:
            return None
        return RBFInterpolator(self.points[self.used], self.shifts[self.used],
                               kernel="thin_plate_spline", smoothing=self.smoothing)


def measure_residual(s1_rgb: np.ndarray, src: np.ndarray, h: np.ndarray, ink: dict, p: dict,
                     seed: int) -> Residual:
    """Warp ``src`` into the S1 frame with ``h``, compare ink proxies tile by tile (phase correlation) and
    fit a thin-plate spline to the shifts, rejecting outliers iteratively."""
    H, W = s1_rgb.shape[:2]
    i1 = ink_proxy(s1_rgb, ink["channel"], ink["blackhat_kernel_px"], 1)
    warped = cv2.warpPerspective(src, h, (W, H), flags=cv2.INTER_AREA)
    valid = cv2.warpPerspective(np.ones(src.shape, np.uint8), h, (W, H), flags=cv2.INTER_NEAREST)
    w3 = np.repeat(to_u8(warped)[..., None], 3, axis=2)
    i2 = ink_proxy(w3, ink["channel"], ink["blackhat_kernel_px"], 1)
    t = p["tile_px"]
    win = cv2.createHanningWindow((t, t), cv2.CV_32F)
    rows = []
    for y in range(0, H - t, int(t * p["tile_step"])):
        for x in range(0, W - t, int(t * p["tile_step"])):
            if valid[y:y + t, x:x + t].min() == 0:
                continue
            a1, a2 = i1[y:y + t, x:x + t], i2[y:y + t, x:x + t]
            if a1.mean() < p["min_ink"] or a2.mean() < p["min_ink"]:
                continue
            (dx, dy), resp = cv2.phaseCorrelate(a2.astype(np.float32), a1.astype(np.float32), win)
            rows.append((x + t / 2, y + t / 2, dx, dy, resp))
    if not rows:
        return Residual(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0, bool),
                        p["smoothing"], float("nan"), float("nan"), float("nan"))
    a = np.array(rows, float)
    pts, sh, resp = a[:, :2], a[:, 2:4], a[:, 4]
    used = resp >= p["min_response"]
    for _ in range(p["outlier_iters"]):
        if used.sum() < 4:
            break
        f = RBFInterpolator(pts[used], sh[used], kernel="thin_plate_spline", smoothing=p["smoothing"])
        loo = _cv_errors(pts, sh, used, p["smoothing"], seed, folds=p["cv_folds"])
        bad = used & (loo > p["outlier_px"])
        if not bad.any():
            break
        used &= ~bad
    errs = _cv_errors(pts, sh, used, p["smoothing"], seed, folds=p["cv_folds"])[used]
    return Residual(pts, sh, resp, used, p["smoothing"],
                    float(np.median(errs)) if len(errs) else float("nan"),
                    float(np.percentile(errs, 90)) if len(errs) else float("nan"),
                    float(np.median(np.hypot(sh[used, 0], sh[used, 1]))) if used.any() else float("nan"))


def _cv_errors(pts, sh, used, smoothing, seed, folds) -> np.ndarray:
    """K-fold prediction error of the spline at each used point (NaN for unused points)."""
    out = np.full(len(pts), np.nan)
    idx = np.flatnonzero(used)
    if len(idx) < folds + 3:
        return out
    rng = np.random.default_rng(seed)
    for fold in np.array_split(rng.permutation(idx), folds):
        train = np.setdiff1d(idx, fold)
        f = RBFInterpolator(pts[train], sh[train], kernel="thin_plate_spline", smoothing=smoothing)
        out[fold] = np.hypot(*(f(pts[fold]) - sh[fold]).T)
    return out


# ---------------------------------------------------------------- band to reference


@dataclass
class BandFit:
    affine: np.ndarray   # 3x3, band px -> reference px
    method: str
    score: float         # ECC correlation, or SIFT inlier count
    confident: bool


def ecc_affine(ref: np.ndarray, band: np.ndarray, p: dict) -> BandFit:
    """Affine from band to reference pixels by ECC on blurred gradient magnitudes at 1/factor."""
    f = p["factor"]

    def grad(a):
        a = downsample(a, f)
        gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), p["blur_px"])

    r, b = grad(ref), grad(band)
    w = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, p["iterations"], p["eps"])
    try:
        cc, w = cv2.findTransformECC(r, b, w, cv2.MOTION_AFFINE, crit, None, p["gauss_size"])
    except cv2.error:
        return BandFit(np.eye(3), "ecc_failed", float("nan"), False)
    # ECC maps reference coordinates to band coordinates (r(x) ~ b(Wx)); invert, and rescale to full res.
    s = lowres_to_full(f)
    ref_to_band = s @ np.vstack([w, [0, 0, 1]]) @ np.linalg.inv(s)
    return BandFit(np.linalg.inv(ref_to_band), "ecc_affine", float(cc), float(cc) >= p["min_cc"])


# ---------------------------------------------------------------- derived images to reference


def _dihedral(k: int, flip: bool, h: int, w: int) -> np.ndarray:
    """3x3 map from pixel-centre coordinates of an h x w image to those of the image after np.fliplr
    (if ``flip``) followed by np.rot90(k) (counter-clockwise)."""
    m = np.eye(3)
    hh, ww = h, w
    if flip:
        m = np.array([[-1, 0, ww - 1], [0, 1, 0], [0, 0, 1]], float) @ m
    for _ in range(k % 4):
        # rot90 CCW: new (x', y') = (y, W - 1 - x), new shape (W, H)
        m = np.array([[0, 1, 0], [-1, 0, ww - 1], [0, 0, 1]], float) @ m
        hh, ww = ww, hh
    return m


def _grad(a: np.ndarray, blur: float) -> np.ndarray:
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), blur)


def dihedral_ecc(img: np.ndarray, ref: np.ndarray, p: dict) -> BandFit:
    """Affine from a derived image (processed or true colour, made on the raw pixel grid) to the reference
    band: the best of the 8 rotations and flips by gradient-magnitude correlation, uniformly rescaled to the
    reference size, then refined by ECC. Gradient magnitude is unaffected by inverted contrast."""
    f = p["factor"]
    rg = _grad(downsample(ref, f), p["blur_px"])
    best = None
    for flip in (False, True):
        for k in range(4):
            a = np.rot90(np.fliplr(img) if flip else img, k)
            sy, sx = ref.shape[0] / a.shape[0], ref.shape[1] / a.shape[1]
            if abs(sy / sx - 1) > p["max_aspect_mismatch"]:
                continue
            small = cv2.resize(np.ascontiguousarray(a), (rg.shape[1], rg.shape[0]), interpolation=cv2.INTER_AREA)
            ig = _grad(small, p["blur_px"])
            v = float(cv2.matchTemplate(ig, rg, cv2.TM_CCOEFF_NORMED)[0, 0])
            if best is None or v > best[0]:
                best = (v, flip, k, a.shape, small)
    if best is None:
        return BandFit(np.eye(3), "dihedral_failed", float("nan"), False)
    v, flip, k, shp, small = best
    # image px -> oriented px -> reference px (uniform rescale between pixel-centre grids)
    sx, sy = ref.shape[1] / shp[1], ref.shape[0] / shp[0]
    scale = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]], float)
    base = scale @ _dihedral(k, flip, *img.shape[:2])
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, p["iterations"], p["eps"])
    oriented = np.ascontiguousarray(np.rot90(np.fliplr(img) if flip else img, k))
    w = np.eye(3)  # reference px -> oriented-and-rescaled px, refined coarse to fine
    cc = v
    for fl in p["ecc_factors"]:
        lf = lowres_to_full(fl)
        r_l = _grad(downsample(ref, fl), p["blur_px"])
        o_l = _grad(cv2.resize(oriented, (r_l.shape[1], r_l.shape[0]), interpolation=cv2.INTER_AREA), p["blur_px"])
        w_l = (np.linalg.inv(lf) @ w @ lf)[:2].astype(np.float32)
        try:
            cc, w_l = cv2.findTransformECC(r_l, o_l, w_l, cv2.MOTION_AFFINE, crit, None, p["gauss_size"])
        except cv2.error:
            return BandFit(np.linalg.inv(w) @ base, "dihedral_ecc_partial", float(cc), False)
        w = lf @ np.vstack([w_l, [0, 0, 1]]) @ np.linalg.inv(lf)
    return BandFit(np.linalg.inv(w) @ base, "dihedral_ecc", float(cc), float(cc) >= p["min_cc"])


def overlap_ncc(img: np.ndarray, ref: np.ndarray, affine: np.ndarray, factor: int, blur: float,
                min_overlap: float) -> float:
    """Validation score shared by all methods: normalised correlation of gradient magnitudes between the
    image warped into the reference grid (at 1/factor) and the reference, over their overlap. NaN when the
    overlap is below ``min_overlap`` of the reference area."""
    lf = lowres_to_full(factor)
    r = downsample(ref, factor)
    li = lowres_to_full(max(1, round(factor * max(img.shape) / max(ref.shape))))
    fi = int(li[0, 0])
    small = downsample(img, fi)
    m = (np.linalg.inv(lf) @ affine @ li)[:2]
    w = cv2.warpAffine(small, m, (r.shape[1], r.shape[0]), flags=cv2.INTER_LINEAR)
    valid = cv2.warpAffine(np.ones(small.shape, np.uint8), m, (r.shape[1], r.shape[0]),
                           flags=cv2.INTER_NEAREST) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if valid.mean() < min_overlap:
        return float("nan")
    a, b = _grad(w, blur)[valid], _grad(r, blur)[valid]
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")
