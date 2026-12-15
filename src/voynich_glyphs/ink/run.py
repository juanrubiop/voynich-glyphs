"""L3: continuous ink maps (full page, S1 frame and resolution) and per-word binarised masks."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.images import checked_path, load_s1
from voynich_glyphs.ink.model import (
    GRAY_COLOUR_DIMS, RGB_COLOUR_DIMS, draw_samples, features_gray, features_rgb, fit, fit_samples, page_mask,
    sample_masks,
)
from voynich_glyphs.registration.s2 import load_gray
from voynich_glyphs.registration.transforms import S2PageTransform

log = logging.getLogger(__name__)
LAYER = "l3"
MAX16 = 65535


@dataclass
class PageInk:
    folio: str
    map_rows: list[dict] = field(default_factory=list)
    mask_rows: list[dict] = field(default_factory=list)
    s1_samples: dict | None = None


def word_region(r: dict, margin: float, shape) -> tuple[int, int, int, int]:
    """Word region in S1 px: the snapped box (registered box if not snapped) grown by ``margin``."""
    x, y, w, h = (r["x"], r["y"], r["w"], r["h"]) if r["snapped"] else (r["box_x"], r["box_y"], r["box_w"], r["box_h"])
    x0, y0 = int(max(np.floor(x - margin), 0)), int(max(np.floor(y - margin), 0))
    x1, y1 = int(min(np.ceil(x + w + margin), shape[1])), int(min(np.ceil(y + h + margin), shape[0]))
    return x0, y0, max(x1 - x0, 0), max(y1 - y0, 0)


def _save_map(path: Path, prob: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.round(np.clip(prob, 0, 1) * MAX16).astype(np.uint16)
    ok, buf = cv2.imencode(".png", data)
    if not ok:
        raise RuntimeError(f"PNG encoding failed for {path}")
    path.write_bytes(buf.tobytes())
    return hashlib.sha256(buf.tobytes()).hexdigest()


def load_map(path: Path) -> np.ndarray:
    """A stored continuous map as float32 in [0, 1]."""
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None or a.dtype != np.uint16:
        raise ValueError(f"{path}: not a 16-bit map")
    return a.astype(np.float32) / MAX16


def _masks(cfg: Config, folio: str, source: str, prob: np.ndarray, valid: np.ndarray, words: list[dict],
           version: str, chash: str) -> list[dict]:
    ic = cfg["ink"]
    rows = []
    for r in words:
        x0, y0, w, h = word_region(r, ic["region_margin_px"], prob.shape)
        if w == 0 or h == 0:
            continue
        sub, vsub = prob[y0:y0 + h, x0:x0 + w], valid[y0:y0 + h, x0:x0 + w]
        cover = float(vsub.mean())
        for t in ic["thresholds"]:
            counts = rle.encode((sub >= t) & vsub)
            rows.append({"word_id": r["word_id"], "folio": folio, "source": source, "threshold": float(t),
                         "x0": x0, "y0": y0, "w": w, "h": h, "rle": counts, "area": rle.area(counts),
                         "coverage": cover, "layer_version": version, "config_hash": chash})
    return rows


def _map_row(cfg, folio, source, kind, band, key, rel, sha, shape, model, valid, version, chash) -> dict:
    return {"folio": folio, "source": source, "kind": kind, "band": band, "image_key": key, "path": rel,
            "sha256": sha, "width": shape[1], "height": shape[0], "valid_fraction": float(valid.mean()),
            "model_json": json.dumps(model.to_json(), sort_keys=True), "layer_version": version,
            "config_hash": chash}


def _s2_selection(cfg: Config, tr: S2PageTransform) -> list[dict]:
    sel = cfg["ink"]["s2"]
    rows = []
    first: dict[str, dict] = {}
    for r in sorted(tr.images.values(), key=lambda r: (r["band"] or "", r["capture_seq"] or 0, r["key"])):
        if sel["require_confident"] and not r["confident"]:
            continue
        if r["kind"] == "raw_band" and r["band"] in sel["bands"] and r["band"] not in first:
            first[r["band"]] = r
        elif r["kind"] in sel["kinds"]:
            rows.append(r)
    return list(first.values()) + rows


def _resample(cfg: Config, tr: S2PageTransform, row: dict, shape) -> tuple[np.ndarray, np.ndarray, bool]:
    """S2 image on the S1 grid (anti-aliased), its validity mask, and whether it is colour."""
    sc = cfg["ink"]["s2"]
    path = checked_path(cfg, row["key"])
    colour = row["kind"] in sc["colour_kinds"]
    if colour:
        with Image.open(path) as im:
            img = np.asarray(im.convert("RGB")).astype(np.float32) / 255.0
    else:
        img = load_gray(path, tuple(cfg["registration"]["s2"]["stretch_percentiles"]))
    img = cv2.GaussianBlur(img, (0, 0), sc["antialias_sigma_px"])
    mx, my = tr.maps(row["key"], shape, sc["remap_step"])
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.remap(np.ones(img.shape[:2], np.uint8), mx, my, cv2.INTER_NEAREST,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return out, valid, colour


def run_page(cfg: Config, folio: str, words: list[dict], s2: bool, pooled=None) -> PageInk:
    """``pooled``: S1 model used when the page has no L2 words (no training samples of its own)."""
    ic = cfg["ink"]
    version, chash = cfg.layer_version(LAYER), cfg.hash
    seed = cfg["project"]["random_seed"]
    out_dir = cfg.path_of("ink")
    res = PageInk(folio)

    sig = ic["feature_smooth_px"]
    rgb = load_s1(cfg, folio)
    feats, lum = features_rgb(cv2.GaussianBlur(rgb, (0, 0), sig), ic["blackhat_kernel_px"])
    page = page_mask(lum, ic["page"])
    if words:
        masks = sample_masks(lum.shape, words, feats[..., 0], page, ic["samples"])
        res.s1_samples = draw_samples(feats, masks, ic["samples"], seed)
        model = fit_samples(res.s1_samples, ic["samples"], RGB_COLOUR_DIMS)
    else:
        model = pooled
    prob = model.score(feats) * page
    rel = f"maps/{folio}/S1.png"
    sha = _save_map(out_dir / rel, prob)
    res.map_rows.append(_map_row(cfg, folio, "S1", "s1", None, None, rel, sha, prob.shape, model, page, version, chash))
    res.mask_rows += _masks(cfg, folio, "S1", prob, page, words, version, chash)

    if s2 and words:
        tr = S2PageTransform.load(cfg, folio)
        for row in _s2_selection(cfg, tr):
            img, valid, colour = _resample(cfg, tr, row, lum.shape)
            img = cv2.GaussianBlur(img, (0, 0), sig)
            if colour:
                f2, _ = features_rgb((np.clip(img, 0, 1) * 255).astype(np.uint8), ic["blackhat_kernel_px"])
            else:
                f2, _ = features_gray(img.astype(np.float32), ic["blackhat_kernel_px"])
            v = valid & page
            m2 = {k: m & v for k, m in sample_masks(lum.shape, words, f2[..., 0], v, ic["samples"]).items()}
            try:
                mod2 = fit(f2, m2, ic["samples"], seed, RGB_COLOUR_DIMS if colour else GRAY_COLOUR_DIMS)
            except ValueError as exc:
                log.warning("%s %s: %s", folio, row["key"], exc)
                continue
            p2 = mod2.score(f2) * v
            source = row["band"] if row["kind"] == "raw_band" else row["kind"]
            rel = f"maps/{folio}/{source}.png"
            sha = _save_map(out_dir / rel, p2)
            res.map_rows.append(_map_row(cfg, folio, source, row["kind"], row["band"], row["key"], rel, sha,
                                         p2.shape, mod2, v, version, chash))
            res.mask_rows += _masks(cfg, folio, source, p2, v, words, version, chash)
    return res


def run(cfg: Config) -> list[PageInk]:
    words = pq.read_table(cfg.path_of("words") / "words.parquet").to_pylist()
    by: dict[str, list[dict]] = defaultdict(list)
    for r in words:
        by[r["folio"]].append(r)
    out, pending = [], []
    for p in cfg["pilot"]:
        if p["folio"] not in by:
            if not cfg["ink"].get("registered_pages_only"):
                pending.append(p)
            continue
        pi = run_page(cfg, p["folio"], by[p["folio"]], bool(p.get("s2")))
        log.info("%s: %d maps, %d masks", p["folio"], len(pi.map_rows), len(pi.mask_rows))
        out.append(pi)
    if pending:
        # Pages without word boxes: S1 map only, from a model fitted to all other pages' samples.
        pooled = fit_samples({c: np.concatenate([pi.s1_samples[c] for pi in out]) for c in out[0].s1_samples},
                             cfg["ink"]["samples"], RGB_COLOUR_DIMS)
        for p in pending:
            pi = run_page(cfg, p["folio"], [], bool(p.get("s2")), pooled=pooled)
            pi.map_rows[0]["kind"] = "s1_pooled_model"
            log.info("%s: no L2 words; S1 map from the pooled model", p["folio"])
            out.append(pi)
    return out
