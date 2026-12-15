"""L1 for the word boxes: register every pilot page's voynichese boxes into the S1 pixel frame."""

from __future__ import annotations

import hashlib
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, replace

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.images import load_s1
from voynich_glyphs.registration.boxes import BoxFile, link_to_it, load_boxes
from voynich_glyphs.registration.fit import coverage, global_fit, pick, refine_lines, score_map
from voynich_glyphs.registration.ink import downsample, ink_proxy
from voynich_glyphs.textalign import AlignCosts

log = logging.getLogger(__name__)
LAYER = "l1"


@dataclass
class PageResult:
    folio: str
    page_row: dict
    line_rows: list[dict]
    box_rows: list[dict]
    overlay: np.ndarray


def _it_words(cfg: Config) -> dict[str, list[dict]]:
    t = pq.read_table(cfg.path_of("transcriptions") / "words.parquet",
                      columns=["reader", "folio", "locus_num", "locus_id", "word_index", "native_first"])
    out: dict[str, list[dict]] = {}
    for r in t.to_pylist():
        if r["reader"] == cfg["registration"]["boxes"]["bridge_reader"]:
            out.setdefault(r["folio"], []).append(r)
    for v in out.values():
        v.sort(key=lambda r: (r["locus_num"], r["word_index"]))
    return out


def _line_of_boxes(link: list[int | None], it: list[dict]) -> list[str | None]:
    """IT locus of each box; an unlinked box takes the locus of the previous linked box (reading order),
    or of the next one at the start of the page."""
    loci = [it[j]["locus_id"] if j is not None else None for j in link]
    last = None
    for i, l in enumerate(loci):
        if l is None:
            loci[i] = last
        else:
            last = l
    nxt = None
    for i in range(len(loci) - 1, -1, -1):
        if loci[i] is None:
            loci[i] = nxt
        else:
            nxt = loci[i]
    return loci


def _x_window(cfg: Config, folio: str, shape: tuple[int, ...]) -> tuple[float, float] | None:
    """Horizontal window for the box frame's centre on single-leaf images (taller than wide; recto or verso);
    None for foldout images (wider than tall), whose panels sit anywhere across the image."""
    m = re.match(r"f\d+([rv])", folio)
    if shape[1] >= shape[0] or not m:
        return None
    return tuple(cfg["registration"]["boxes"]["global"]["centre_x_window"][m.group(1)])


class WritingMask:
    """Writing pieces judged by an earlier build's L9 (``registration.boxes.writing_mask``): for the listed pages
    the ink proxies are limited to the writing L9 found on their S1 image (under whichever folio name L9 ran
    it), so the box fit cannot lock onto drawings. The table is an input of this build, pinned by its SHA-256
    in the config."""

    def __init__(self, cfg: Config):
        wm = cfg["registration"]["boxes"].get("writing_mask")
        self.p = wm
        self.rows = None
        if not wm:
            return
        path = cfg.root / wm["candidates"]
        # A later L9 run can replace the source. Store its pinned generation with the consuming build.
        snapshot = cfg.path_of("processed") / "inputs" / wm["sha256"] / path.name
        if snapshot.is_file():
            path = snapshot
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != wm["sha256"]:
            raise ValueError(f"{path}: SHA-256 {digest} differs from the pinned {wm['sha256']}")
        self.image_of = {p["folio"]: str(p["s1_image_id"]) for p in cfg["pilot"]}
        images = {self.image_of[f] for f in wm["pages"]}
        self.rows = defaultdict(list)
        rows = pq.read_table(pa.BufferReader(data),
                             columns=["s1_image_id", "x0", "y0", "x1", "y1", "rle"],
                             filters=[("s1_image_id", "in", list(images)), ("verdict", "in", wm["verdicts"]),
                                      ("origin", "in", wm["origins"])])
        for r in rows.to_pylist():
            self.rows[r["s1_image_id"]].append(r)

    def mask(self, folio: str, shape: tuple[int, int]) -> np.ndarray | None:
        if self.rows is None or folio not in self.p["pages"]:
            return None
        m = np.zeros(shape, np.uint8)
        for r in self.rows[self.image_of[folio]]:
            m[r["y0"]:r["y1"], r["x0"]:r["x1"]] |= rle.decode(r["rle"], (r["y1"] - r["y0"], r["x1"] - r["x0"]))
        k = int(self.p["dilate_px"])
        return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2)) if k > 0 else m


def register_page(cfg: Config, folio: str, bf: BoxFile, it: list[dict], wmask: WritingMask | None = None
                  ) -> PageResult:
    rc = cfg["registration"]
    bc = rc["boxes"]
    version, chash = cfg.layer_version(LAYER), cfg.hash
    rgb = load_s1(cfg, folio)
    ip = rc["ink_proxy"]
    fw, fr = rc["work_downsample"], rc["refine_downsample"]
    ink_w = ink_proxy(rgb, ip["channel"], ip["blackhat_kernel_px"], fw)
    ink_r = ink_proxy(rgb, ip["channel"], ip["blackhat_kernel_px"], fr)
    writing = wmask.mask(folio, rgb.shape[:2]) if wmask is not None else None
    if writing is not None:  # ink outside the given writing is not ink for the fit (nor for its coverage proxy)
        ink_w = ink_w * (downsample(writing.astype(np.float32), fw) > 0)
        ink_r = ink_r * (downsample(writing.astype(np.float32), fr) > 0)

    frame = [(b.x, b.y, b.w, b.h) for b in bf.boxes]
    gc = bc["global"]
    ring = bc["coverage_ring_px"]
    gf = global_fit(ink_w, frame, rgb.shape[0], bf.frame_h, fw, gc, bf.frame_w,
                    _x_window(cfg, folio, rgb.shape),
                    rescore=lambda rs: float(np.nanmedian(coverage(ink_w, rs, fw, ring))))
    g_rects = [gf.apply(r) for r in frame]

    link = link_to_it(bf.boxes, it, AlignCosts.from_cfg(bc["link"]), bc["link"]["drop_chars"])
    lines = _line_of_boxes(link, it)

    order = list(dict.fromkeys(lines))
    groups = [[i for i, l in enumerate(lines) if l == lid] for lid in order]
    maps = [score_map(ink_r, [g_rects[i] for i in idx], fr, bc["line"]) for idx in groups]
    shifts, field = refine_lines(maps, float(max(rgb.shape[:2])), bc["line"])
    line_shift = dict(zip(order, shifts))
    line_rows = []
    for lid, idx, sh, m in zip(order, groups, shifts, maps):
        fx, fy = field(m.cx, m.cy)
        line_rows.append({"folio": folio, "line_id": lid, "n_boxes": len(idx), "dx": sh.dx, "dy": sh.dy,
                          "field_dx": float(fx), "field_dy": float(fy), "score": sh.score,
                          "accepted": sh.accepted, "layer_version": version, "config_hash": chash})
    l_rects = [(x + line_shift[lines[i]].dx, y + line_shift[lines[i]].dy, w, h)
               for i, (x, y, w, h) in enumerate(g_rects)]

    wc = bc["word"]
    w_shift = [pick(score_map(ink_r, [r], fr, wc), (0.0, 0.0), wc["prior_sigma_px"], wc["prior_weight"],
                    wc["min_score"]) for r in l_rects]
    f_rects = [(x + s.dx, y + s.dy, w, h) for (x, y, w, h), s in zip(l_rects, w_shift)]

    cov = {name: coverage(ink_r, rs, fr, ring) for name, rs in
           (("global", g_rects), ("line", l_rects), ("word", f_rects))}

    box_rows = []
    for i, b in enumerate(bf.boxes):
        j = link[i]
        x, y, w, h = f_rects[i]
        box_rows.append({
            "folio": folio, "box_index": b.index, "box_text": b.text,
            "frame_x": b.x, "frame_y": b.y, "frame_w": b.w, "frame_h": b.h,
            "x": x, "y": y, "w": w, "h": h,
            "line_id": lines[i], "it_locus_id": it[j]["locus_id"] if j is not None else None,
            "it_word_index": it[j]["word_index"] if j is not None else None,
            "line_dx": line_shift[lines[i]].dx, "line_dy": line_shift[lines[i]].dy,
            "word_dx": w_shift[i].dx, "word_dy": w_shift[i].dy,
            "word_score": w_shift[i].score, "word_accepted": w_shift[i].accepted,
            "coverage_global": float(cov["global"][i]), "coverage_line": float(cov["line"][i]),
            "coverage_word": float(cov["word"][i]),
            "layer_version": version, "config_hash": chash,
        })
    med = {k: float(np.nanmedian(v)) for k, v in cov.items()}
    page_row = {
        "folio": folio, "box_key": bf.key, "frame_w": bf.frame_w, "frame_h": bf.frame_h,
        "s1_width": rgb.shape[1], "s1_height": rgb.shape[0], "n_boxes": len(bf.boxes),
        "n_linked": sum(1 for j in link if j is not None), "n_lines": len(order),
        "scale": gf.scale, "tx": gf.tx, "ty": gf.ty, "global_score": gf.score,
        "coverage_global_median": med["global"], "coverage_line_median": med["line"],
        "coverage_word_median": med["word"],
        "layer_version": version, "config_hash": chash,
    }
    overlay = _overlay(rgb, g_rects, f_rects, lines, cfg["registration"]["qa"])
    return PageResult(folio, page_row, line_rows, box_rows, overlay)


def _overlay(rgb, g_rects, f_rects, lines, q) -> np.ndarray:
    """Global placement in blue, final boxes in a colour per line, drawn at the QA scale."""
    k = q["overlay_scale"]
    img = cv2.cvtColor(cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
    palette = q["line_palette_bgr"]
    ids = {l: n for n, l in enumerate(dict.fromkeys(lines))}
    for (x, y, w, h) in g_rects:
        cv2.rectangle(img, (int(x * k), int(y * k)), (int((x + w) * k), int((y + h) * k)), (255, 120, 0), 1)
    for (x, y, w, h), l in zip(f_rects, lines):
        c = palette[ids[l] % len(palette)]
        cv2.rectangle(img, (int(x * k), int(y * k)), (int((x + w) * k), int((y + h) * k)), tuple(c), 2)
    return img


def run(cfg: Config) -> list[PageResult]:
    it = _it_words(cfg)
    out = []
    # pages whose box fit failed visual review: treated like pages without boxes (no words downstream; the
    # coverage layer looks for their writing instead)
    excluded = cfg["registration"]["boxes"].get("exclude_pages") or {}
    wmask = WritingMask(cfg)
    for p in cfg["pilot"]:
        if p["folio"] in excluded:
            log.info("%s: boxes excluded (%s)", p["folio"], excluded[p["folio"]])
            continue
        bf = load_boxes(cfg, p["folio"])
        if bf is None:
            log.info("%s: no word boxes", p["folio"])
            continue
        if cfg["registration"]["boxes"].get("drop_origin_boxes"):
            # a box at exactly the frame origin has no coordinates in the source (f76v 'chckhey'); kept, it
            # stretches the fit template off the image
            gone = [b for b in bf.boxes if b.x == 0 and b.y == 0]
            if gone:
                log.info("%s: dropped %d box(es) at the frame origin: %s", p["folio"], len(gone),
                         ", ".join(f"{b.index} {b.text!r}" for b in gone))
                bf = replace(bf, boxes=[b for b in bf.boxes if not (b.x == 0 and b.y == 0)])
        res = register_page(cfg, p["folio"], bf, it.get(p["folio"], []), wmask)
        log.info("%s: scale %.4f, %d/%d boxes linked, coverage median global %.2f line %.2f word %.2f",
                 p["folio"], res.page_row["scale"], res.page_row["n_linked"], res.page_row["n_boxes"],
                 res.page_row["coverage_global_median"], res.page_row["coverage_line_median"],
                 res.page_row["coverage_word_median"])
        out.append(res)
    return out


def overlay_from_tables(cfg: Config, folio: str) -> np.ndarray:
    """Redraw the box overlay from the stored L1 tables (global placement from the page fit, final boxes)."""
    tdir = cfg.path_of("registration")
    filters = [("folio", "=", folio)]
    pages = pq.read_table(tdir / "box_pages.parquet", filters=filters).to_pylist()
    transforms = {p.get("box_source"): (p["scale"], p["tx"], p["ty"]) for p in pages}
    boxes = sorted(pq.read_table(tdir / "boxes.parquet", filters=filters).to_pylist(),
                   key=lambda b: b["box_index"])
    g_rects = []
    for b in boxes:
        # Standalone model tables record the source on the page only.
        s, tx, ty = transforms[b.get("box_source")] if len(pages) > 1 else next(iter(transforms.values()))
        g_rects.append((s * b["frame_x"] + tx, s * b["frame_y"] + ty, s * b["frame_w"], s * b["frame_h"]))
    f_rects = [(b["x"], b["y"], b["w"], b["h"]) for b in boxes]
    return _overlay(load_s1(cfg, folio), g_rects, f_rects, [b["line_id"] for b in boxes], cfg["registration"]["qa"])
