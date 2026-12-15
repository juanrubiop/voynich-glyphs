"""L2: one row per word box in S1 pixels, snapped to ink, with the aligned readings (SPEC section 5)."""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from itertools import groupby

import cv2
import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs.config import Config
from voynich_glyphs.images import load_s1
from voynich_glyphs.ivtff.parser import HIGH_RE
from voynich_glyphs.registration.ink import ink_proxy
from voynich_glyphs.textalign import AlignCosts, Op, align, levenshtein, norm_dist
from voynich_glyphs.words.snap import page_threshold, reviewed_ring_snap, reviewed_snap_ties, snap_page

log = logging.getLogger(__name__)
LAYER = "l2"
PAGE_META = ("quire", "illustration", "language", "hand", "currier_hand")


def word_id(folio: str, rect, version: str) -> str:
    """Deterministic id from page, registered geometry (rounded to whole pixels) and layer version."""
    x, y, w, h = (int(round(v)) for v in rect)
    return hashlib.sha256(f"{folio}:{x}:{y}:{w}:{h}:{version}".encode()).hexdigest()[:16]


def _words(cfg: Config) -> dict[tuple[str, str], list[dict]]:
    """Transcription words keyed by (reader, locus_id), in order."""
    t = pq.read_table(cfg.path_of("transcriptions") / "words.parquet",
                      columns=["reader", "folio", "locus_id", "word_index", "native", "eva_first",
                               "sep_after"]).to_pylist()
    out: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in t:
        out[(r["reader"], r["locus_id"])].append(r)
    for v in out.values():
        v.sort(key=lambda r: r["word_index"])
    return out


def _lines(cfg: Config) -> dict[tuple[str, str], dict]:
    t = pq.read_table(cfg.path_of("transcriptions") / "lines.parquet",
                      columns=["reader", "locus_id", "folio", "locus_type", *PAGE_META]).to_pylist()
    return {(r["reader"], r["locus_id"]): r for r in t}


def _atomic_eva(text: str) -> str:
    return HIGH_RE.sub(lambda m: chr(int(m[1])), text)


def _isolated_signs(ops: list[Op], source: list[str], reader: list[str]):
    """Keep isolated signs in order between exact matches, allowing a locus end as one boundary."""
    for exact, chunk in groupby(ops, key=lambda op: op.kind == "1:1" and source[op.a[0]] == reader[op.b[0]]):
        block = list(chunk)
        ii = [i for op in block for i in op.a]
        jj = [j for op in block for j in op.b]
        if (not exact and len(block) < len(ops) and len(ii) == len(jj) and any(source[i] == "?" for i in ii)
                and all(len(_atomic_eva(source[i])) == 1 for i in ii)
                and all(len(_atomic_eva(reader[j])) == 1 for j in jj)
                and any(op.kind != "1:1" for op in block)):
            for i, j in zip(ii, jj):
                yield Op((i,), (j,), norm_dist(_atomic_eva(source[i]), _atomic_eva(reader[j])))
        else:
            yield from block


def _repair_reader_gaps(ops: list[Op], source: list[str], reader: list[str], costs: AlignCosts):
    """Reconsider skips inside existing groups without moving the surrounding 1:1 anchors."""
    for paired, chunk in groupby(ops, key=lambda op: op.kind == "1:1"):
        block = list(chunk)
        skipped = {j for op in block if not op.a for j in op.b}
        ii = [i for op in block for i in op.a]
        jj = [j for op in block for j in op.b]
        if paired or not skipped or not ii:
            yield from block
            continue
        # IVTFF encodes an extended glyph as @nnn;. Count it once when scoring spelling differences.
        a = [_atomic_eva(source[i]) for i in ii]
        b = [_atomic_eva(reader[j]) for j in jj]
        retry = align(a, b, costs)
        if any(not op.a or not op.b for op in retry):
            yield from block
            continue
        # A previously skipped word can join a split only if it improves the spelling of the source.
        supported = True
        for op in retry:
            if len(op.b) > 1:
                it_text = "".join(a[i] for i in op.a)
                full = levenshtein(it_text, "".join(b[j] for j in op.b))
                for j in op.b:
                    if jj[j] in skipped and full >= levenshtein(it_text, "".join(b[k] for k in op.b if k != j)):
                        supported = False
        if supported:
            for op in retry:
                yield Op(tuple(ii[i] for i in op.a), tuple(jj[j] for j in op.b), op.cost)
        else:
            yield from block


def reviewed_indices(rules, locus_id, source_reader, source_index, reader, indices):
    """Reserve reviewed reader words for their configured physical-box identities."""
    reserved = set()
    chosen = None
    for rule in rules:
        if rule["locus_id"] != locus_id or reader not in rule["readers"]:
            continue
        assigned = rule["readers"][reader]
        if len(assigned) > 1 or reserved.intersection(assigned):
            raise ValueError(f"{reader} {locus_id}: ambiguous reviewed link")
        reserved.update(assigned)
        if (rule["source_reader"], rule["source_index"]) == (source_reader, source_index):
            if chosen is not None:
                raise ValueError(f"{source_reader} {locus_id}/{source_index}: repeated reviewed link")
            chosen = assigned
    return list(chosen) if chosen is not None else [i for i in indices if i not in reserved]


def _reviewed_groups(mapping, it, other, groups):
    """Pool crossing word boundaries once at L5 using a shared ordered reader-index tuple."""
    for group in groups:
        reader = other[0]["reader"]
        if (group["locus_id"] != it[0]["locus_id"] or group["source_reader"] != it[0]["reader"]
                or reader not in group["readers"]):
            continue
        src, dst = group["source_indices"], group["readers"][reader]
        for indices, tokens in [(src, it), (dst, other)]:
            if (len(indices) < 2 or indices != list(range(indices[0], indices[-1] + 1))
                    or set(indices) - {w["word_index"] for w in tokens}):
                raise ValueError(f"{group['locus_id']}: invalid joint word group")
        if any((set(js) - set(dst) if i in src else set(js) & set(dst)) for i, (js, _, _) in mapping.items()):
            raise ValueError(f"{group['locus_id']}: reader alignment crosses the configured joint group")
        a = "".join(_atomic_eva(w["eva_first"]) for w in it if w["word_index"] in src)
        b = "".join(_atomic_eva(w["eva_first"]) for w in other if w["word_index"] in dst)
        cost = norm_dist(a, b)
        for i in src:
            mapping[i] = (dst, "merge", cost)


def align_locus(it: list[dict], other: list[dict], costs: AlignCosts, *, reviewed_links=(), reviewed_groups=()
                ) -> dict[int, tuple[list[int], str, float]]:
    """IT word index -> (other word indices, alignment kind, cost share)."""
    out: dict[int, tuple[list[int], str, float]] = {}
    source = [w["eva_first"] for w in it]
    reader = [w["eva_first"] for w in other]
    ops = align(source, reader, costs)
    if costs.repair_gaps and "?" in source:
        ops = list(_isolated_signs(ops, source, reader))
    if costs.repair_gaps and any(not op.a for op in ops):
        ops = list(_repair_reader_gaps(ops, source, reader, costs.repair_gaps))
    for op in ops:
        for i in op.a:
            out[it[i]["word_index"]] = ([other[j]["word_index"] for j in op.b], op.kind, op.cost)
    if reviewed_links and it and other:
        locus, src, rd = it[0]["locus_id"], it[0]["reader"], other[0]["reader"]
        rules = [r for r in reviewed_links if r["locus_id"] == locus and rd in r["readers"]]
        if rules:
            src_words = {w["word_index"]: w["eva_first"] for w in it}
            rd_words = {w["word_index"]: w["eva_first"] for w in other}
            reviewed = {r["source_index"] for r in rules if r["source_reader"] == src}
            for rule in rules:
                if ((rule["source_reader"] == src and rule["source_index"] not in src_words)
                        or any(i not in rd_words for i in rule["readers"][rd])):
                    raise ValueError(f"{locus}: reviewed link refers to an unknown transcription word")
            for index, (indices, kind, cost) in out.items():
                ids = reviewed_indices(rules, locus, src, index, rd, indices)
                if ids != indices or index in reviewed:
                    if not ids:
                        out[index] = ([], "unmatched", costs.gap)
                    elif len(ids) == 1:
                        score = norm_dist(_atomic_eva(src_words[index]), _atomic_eva(rd_words[ids[0]]))
                        out[index] = (ids, "1:1", score)
                    else:
                        out[index] = (ids, kind, cost)
    if reviewed_groups and it and other:
        _reviewed_groups(out, it, other, reviewed_groups)
    return out


def has_additional_boxes(cfg: Config) -> bool:
    return bool(cfg["registration"].get("assembly", {}).get("additional_box_sources"))


def build_page(cfg: Config, folio: str, boxes: list[dict], words, lines) -> tuple[list[dict], dict, np.ndarray]:
    wc = cfg["words"]
    version, chash = cfg.layer_version(LAYER), cfg.hash
    readers = wc["readers"]
    bridge = cfg["registration"]["boxes"]["bridge_reader"]
    costs = AlignCosts.from_cfg(wc["align"])
    rgb = load_s1(cfg, folio)
    ip = wc["snap"]["ink_proxy"]
    ink = ink_proxy(rgb, ip["channel"], ip["blackhat_kernel_px"], 1)
    rects = [(b["x"], b["y"], b["w"], b["h"]) for b in boxes]
    thr = page_threshold(ink, rects)
    binary = (ink >= thr).astype(np.uint8)

    # Fitted boxes use their IT link. A model box can use a different transcription at loci IT lacks.
    links = [(b["source_reader"], b["line_id"], b["source_word_index"])
             if b.get("source_reader") else (bridge, b["it_locus_id"], b["it_word_index"])
             for b in boxes]
    amap = {}
    for source, lid in {(source, lid) for source, lid, _ in links if lid}:
        source_words = words.get((source, lid), [])
        for r in readers:
            amap[(source, lid, r)] = align_locus(source_words, words.get((r, lid), []), costs,
                                                  reviewed_links=wc.get("reviewed_links", ()),
                                                  reviewed_groups=wc.get("reviewed_groups", ()))

    # Line ids: the IT locus where linked, else {folio}.L{n} numbered in box order.
    unl = {}
    rows = []
    for b, (_, lid, _) in zip(boxes, links):
        if not lid:
            unl.setdefault(b["line_id"] or "", len(unl) + 1)
    fill_spec = cfg.data.get("model_fill", {})
    conflict = fill_spec.get("reviewed_conflicts", {}).get(folio)
    prefer = reviewed_snap_ties(boxes, conflict)
    ring_prefer, skip_attach = reviewed_ring_snap(boxes, fill_spec.get("reviewed_ring_overlap", []), folio)
    snapped = snap_page(binary, rects, wc["snap"], prefer_over=prefer | ring_prefer, skip_attach=skip_attach)
    for b, r, s, (source, lid, index) in zip(boxes, rects, snapped, links):
        line_id = lid if lid else f"{folio}.L{unl[b['line_id'] or '']}"
        zl_line = lines.get((wc["metadata_reader"], lid)) if lid else None
        source_line = lines.get((source, lid)) if lid else None
        meta_src = zl_line or source_line or {}
        it_words = words.get((bridge, b["it_locus_id"]), []) if b["it_locus_id"] else []
        it_w = next((w for w in it_words if w["word_index"] == b["it_word_index"]), None)
        row = {
            "word_id": word_id(folio, r, version), "folio": folio, "box_index": b["box_index"],
            "line_id": line_id, "order_in_line": index,
            "box_x": r[0], "box_y": r[1], "box_w": r[2], "box_h": r[3],
            "x": s.rect[0], "y": s.rect[1], "w": s.rect[2], "h": s.rect[3],
            "polygon_x": [float(v) for v in s.polygon[:, 0]], "polygon_y": [float(v) for v in s.polygon[:, 1]],
            "snapped": s.snapped, "n_components": s.n_components, "ink_px": s.ink_px, "ink_threshold": thr,
            "box_text": b["box_text"], "it_locus_id": b["it_locus_id"], "it_word_index": b["it_word_index"],
            "it_word": it_w["eva_first"] if it_w else None,
            "locus_type": meta_src.get("locus_type"),
            **{k: meta_src.get(k) for k in PAGE_META},
            "layer_version": version, "config_hash": chash,
        }
        if has_additional_boxes(cfg):
            row["box_source"] = b["box_source"]
        for rd in readers:
            k = rd.lower()
            a = amap.get((source, lid, rd), {}).get(index) if lid else None
            rw = words.get((rd, lid), []) if lid else []
            sel = [w for w in rw if a and w["word_index"] in a[0]]
            row[f"{k}_locus_id"] = lid if rw else None
            row[f"{k}_word_indices"] = [w["word_index"] for w in sel]
            row[f"{k}_words"] = [w["eva_first"] for w in sel]
            row[f"{k}_native"] = [w["native"] for w in sel]
            row[f"{k}_alignment"] = a[1] if a else "unmatched"
            row[f"{k}_cost"] = float(a[2]) if a else None
            row[f"{k}_sep_after"] = sel[-1]["sep_after"] if sel else None
        rows.append(row)
    # Compress the transcription indices of placed words into consecutive L2 order, using x for unlinked boxes.
    by_line: dict[str, list[dict]] = defaultdict(list)
    line_sources = defaultdict(set)
    for row, (source, _, _) in zip(rows, links):
        by_line[row["line_id"]].append(row)
        line_sources[row["line_id"]].add(source)
    for lid, rs in by_line.items():
        rs.sort(key=lambda r: (r["order_in_line"] is None, r["order_in_line"], r["box_x"]))
        if len(line_sources[lid]) > 1:
            # Source indices from two readers can coincide even for distinct successive words.
            for rd in readers:
                indices = rd.lower() + "_word_indices"
                if all(r[indices] for r in rs):
                    rs.sort(key=lambda r: r[indices][0])
                    break
        for n, row in enumerate(rs):
            row["order_in_line"] = n
    overlay = _overlay(rgb, rows, cfg["words"]["qa"])
    return rows, {"folio": folio, "ink_threshold": thr}, overlay


def _overlay(rgb, rows, q) -> np.ndarray:
    """Snapped polygons coloured by the ZL alignment kind; registered boxes in thin grey."""
    k = q["overlay_scale"]
    img = cv2.cvtColor(cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
    colours = q["alignment_colours_bgr"]
    for r in rows:
        x, y, w, h = r["box_x"], r["box_y"], r["box_w"], r["box_h"]
        cv2.rectangle(img, (int(x * k), int(y * k)), (int((x + w) * k), int((y + h) * k)), (160, 160, 160), 1)
        pts = np.c_[r["polygon_x"], r["polygon_y"]] * k
        c = tuple(colours[r[f"{q['colour_reader'].lower()}_alignment"]])
        cv2.polylines(img, [pts.astype(np.int32)], True, c, 2)
    return img


def run(cfg: Config):
    boxes = pq.read_table(cfg.path_of("registration") / "boxes.parquet").to_pylist()
    words, lines = _words(cfg), _lines(cfg)
    by_page: dict[str, list[dict]] = defaultdict(list)
    for b in boxes:
        by_page[b["folio"]].append(b)
    out = []
    for p in cfg["pilot"]:
        if p["folio"] not in by_page:
            continue
        bs = sorted(by_page[p["folio"]], key=lambda b: b["box_index"])
        rows, info, overlay = build_page(cfg, p["folio"], bs, words, lines)
        n11 = {rd: sum(r[f"{rd.lower()}_alignment"] == "1:1" for r in rows) for rd in cfg["words"]["readers"]}
        log.info("%s: %d words, snapped %d, 1:1 %s", p["folio"], len(rows), sum(r["snapped"] for r in rows), n11)
        out.append((p["folio"], rows, info, overlay))
    return out
