"""QA for L10: how much L9 writing was attached, what it changed in the words that got it, and how much the
rest moved. Figures are proxies (SPEC section 8), not accuracy."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.images import load_s1
from voynich_glyphs.recover.comparison import DifferentBaseline, compare, comparison_lines


def _pct(a, b) -> str:
    return f"{100 * a / b:.1f}%" if b else "-"


def _paste(shape: tuple[int, int], m: np.ndarray, ox: int, oy: int) -> np.ndarray:
    """``m`` placed at (ox, oy) in a zero array of ``shape``, clipped."""
    full = np.zeros(shape, np.uint8)
    sy0, sx0 = max(0, -oy), max(0, -ox)
    ey, ex = min(m.shape[0], shape[0] - oy), min(m.shape[1], shape[1] - ox)
    if ey > sy0 and ex > sx0:
        full[oy + sy0:oy + ey, ox + sx0:ox + ex] = m[sy0:ey, sx0:ex]
    return full


def _sheet(cfg: Config, rc: dict, res: dict, old_units: dict, readers: list[str], path: Path) -> int:
    q = rc["qa"]
    rec = res["recovered"]
    words = sorted(rec, key=lambda w: -int(rec[w][2].sum()))[:q["examples"]]
    new_units = defaultdict(list)
    for u in res["units"]:
        if u["word_id"] in rec and u["method"] in readers:
            new_units[u["word_id"]].append(u)
    folio_of = {u["word_id"]: u["folio"] for u in res["units"] if u["word_id"] in rec}
    rows, cache = [], {}
    k, pad = q["example_scale"], q["pad_px"]
    for wid in words:
        if wid not in folio_of:
            continue
        f = folio_of[wid]
        if f not in cache:
            cache.clear()
            cache[f] = load_s1(cfg, f)
        rgb = cache[f]
        ux0, uy0, r = rec[wid]
        method = next((m for m in readers if any(u["method"] == m for u in new_units[wid])), None)
        before = [u for u in old_units.get(wid, []) if u["method"] == method]
        after = [u for u in new_units[wid] if u["method"] == method]
        boxes = [(ux0, uy0, ux0 + r.shape[1], uy0 + r.shape[0])] + [
            (u["region_x0"], u["region_y0"], u["region_x0"] + u["region_w"], u["region_y0"] + u["region_h"])
            for u in before + after]
        x0 = max(min(b[0] for b in boxes) - pad, 0)
        y0 = max(min(b[1] for b in boxes) - pad, 0)
        x1 = min(max(b[2] for b in boxes) + pad, rgb.shape[1])
        y1 = min(max(b[3] for b in boxes) + pad, rgb.shape[0])
        panels = []
        for units, show_rec in ((before, False), (after, True)):
            img = rgb[y0:y1, x0:x1].astype(np.float32).copy()
            if show_rec:
                m = _paste(img.shape[:2], r.astype(np.uint8), ux0 - x0, uy0 - y0) > 0
                img[m] = 0.5 * img[m] + 0.5 * np.array([220, 0, 190], np.float32)
            img = cv2.resize(img.clip(0, 255).astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
            for i, u in enumerate(sorted(units, key=lambda u: u["position"])):
                mm = rle.decode(u["rle"], (u["region_h"], u["region_w"])).astype(np.uint8)
                full = _paste((y1 - y0, x1 - x0), mm, u["region_x0"] - x0, u["region_y0"] - y0)
                full = cv2.resize(full, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
                cnts, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cnts, -1, (0, 110, 255) if i % 2 else (0, 170, 0), 2)
            panels.append(img)
        rows.append(np.hstack([panels[0], np.full((panels[0].shape[0], 12, 3), 255, np.uint8), panels[1]]))
    if not rows:
        return 0
    wmax = max(r.shape[1] for r in rows)
    sheet = np.vstack([cv2.copyMakeBorder(r, 0, 12, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
                       for r in rows])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q["jpeg_quality"]])
    return len(rows)


def report(cfg: Config, rc: dict, res: dict, l9_pages) -> Path:
    gc = cfg["glyphs"]
    readers = list(gc["readers"])
    rec = res["recovered"]
    att = res["attachments"]
    directory = cfg.path_of("processed") / rc.get("output_dir", "l10")
    qdir = directory / "qa" if "output_dir" in rc else cfg.path_of("qa") / "recover"
    qdir.mkdir(parents=True, exist_ok=True)
    out: list[str] = []
    w = out.append
    w("# L10 recover: QA report")
    w("")
    if review := res.get("attachment_review"):
        w(f"Config hash `{cfg.hash}`, recover config `{att[0]['recover_config_hash'] if att else '-'}`. "
          f"The L9 run lists {len(l9_pages or [])} pages. This count includes any partially judged pages. Figures are proxies.")
        w("")
        if "comparison_dir" in rc:
            baseline = cfg.path_of("processed") / rc["comparison_dir"]
            try:
                out.extend(comparison_lines(*compare(cfg, rc, baseline, directory)))
            except DifferentBaseline as exc:
                w(f"Before/after comparison unavailable. {exc}")
                w("")
        w("## Review of proposed word assignments")
        w("")
        w(f"The configured vote thresholds kept {review['rejections_removed_by_threshold']:,} of "
          f"{review['legacy_rejections']:,} earlier L11 rejections on their proposed word. "
          f"{review['stale_rejections']:,} earlier rejections had changed geometry. "
          f"Including qualifying unsure votes, {review['rejected_parts']:,} parts moved off the original word.")
        w("")
        w("| Destination of the proposed part | Parts | Pixels |")
        w("|---|---:|---:|")
        for route, counts in review["routes"].items():
            w(f"| {route} | {counts['parts']:,} | {counts['pixels']:,} |")
        w("")
        counts = res["writing_pixels"]
        w(f"Of {counts['candidates']:,} L9 candidate pixels, {counts['reader']:,} word-assigned pixels "
          f"appear in reader units, {counts['free']:,} in free units, {counts['folio_number']:,} "
          f"in folio-number units and {counts['excluded_drawing']:,} in the drawing archive. "
          f"Free units include {counts['initially_unattached']:,} originally unattached pixels and "
          f"{counts['reader_residual']:,} word-assigned pixels outside all reader masks.")
    else:
        w(f"Config hash `{cfg.hash}`, recover config `{att[0]['recover_config_hash'] if att else '-'}`. "
          f"L9 pages judged: {len(l9_pages) if l9_pages else 'unknown'}. Figures are proxies (SPEC section 8).")
    w("")
    w("## Original L10 proposals" if review else "## Writing pieces from L9")
    w("")
    st = Counter(r["status"] for r in att)
    px = Counter()
    for r in att:
        px[r["status"]] += r["n_px"]
    tot_px = sum(px.values())
    w(f"{len(att)} pieces ({tot_px} px): attached to one word {st['attached']} ({_pct(px['attached'], tot_px)} of "
      f"the pixels), split over several {st['split']} ({_pct(px['split'], tot_px)}), unattached {st['unattached']} "
      f"({_pct(px['unattached'], tot_px)}; left for the next step: writing away from any transcribed word).")
    w("")
    free = res.get("free_units", [])
    if review:
        w("The per-folio proposal counts precede review. The free-unit column counts the reviewed output.")
    else:
        w(f"Unattached pieces become unlabelled free units: {sum(u['method'] == 'cc' for u in free)} components, "
          f"{sum(u['method'] == 'cc_projection' for u in free)} after projection splits along each piece's axis.")
    w("")
    w("| folio | pieces | attached | split | unattached | unattached px | free units (cc_projection) |")
    w("|---|---|---|---|---|---|---|")
    per = defaultdict(Counter)
    for r in att:
        per[r["folio"]][r["status"]] += 1
        if r["status"] == "unattached":
            per[r["folio"]]["upx"] += r["n_px"]
    for u in free:
        per[u["folio"]]["free"] += u["method"] == "cc_projection"
    for f, c in per.items():
        w(f"| {f} | {c['attached'] + c['split'] + c['unattached']} | {c['attached']} | {c['split']} | "
          f"{c['unattached']} | {c['upx']} | {c['free']} |")
    w("")

    # before / after on the words that got ink
    old_units = defaultdict(list)
    for u in pq.read_table(cfg.path_of("glyphs") / "units.parquet",
                           columns=["word_id", "unit_id", "method", "position", "rle", "region_x0", "region_y0",
                                    "region_w", "region_h", "cost"]).to_pylist():
        old_units[u["word_id"]].append(u)
    old_words = {(r["word_id"], r["method"]): r for r in
                 pq.read_table(cfg.path_of("glyphs") / "words.parquet").to_pylist()}
    new_words = {(r["word_id"], r["method"]): r for r in res["words"]}
    w(f"## Words that got recovered ink ({len(rec)} words, {sum(int(v[2].sum()) for v in rec.values())} px)")
    w("")
    w("Reader alignment status before (L5) and after (L10), counted over those words:")
    w("")
    trans = Counter()
    for (wid, m), r in new_words.items():
        if wid in rec and m in readers:
            o = old_words.get((wid, m))
            trans[(o["status"] if o else "-", r["status"])] += 1
    w("| L5 status | L10 status | words x readers |")
    w("|---|---|---|")
    for (a, b), n in sorted(trans.items(), key=lambda x: -x[1]):
        w(f"| {a} | {b} | {n} |")
    w("")
    new_units = defaultdict(list)
    for u in res["units"]:
        new_units[u["word_id"]].append(u)
    inside, total = 0, 0
    cost_old, cost_new = [], []
    for wid, (_, _, r) in rec.items():
        total += int(r.sum())
        inside += max([sum(u["recovered_px"] for u in new_units[wid] if u["method"] == m) for m in readers] or [0])
        for m in readers:
            o, n = old_words.get((wid, m)), new_words.get((wid, m))
            if o and n and o["total_cost"] is not None and n["total_cost"] is not None and o["n_units"] and n["n_units"]:
                cost_old.append(o["total_cost"] / o["n_units"])
                cost_new.append(n["total_cost"] / n["n_units"])
    w(f"Recovered pixels inside reader units (best reader per word): {_pct(inside, total)}. Mean glyph cost per "
      f"unit on words aligned before and after: {np.mean(cost_old) if cost_old else float('nan'):.3f} -> "
      f"{np.mean(cost_new) if cost_new else float('nan'):.3f} ({len(cost_old)} word x reader pairs; lower is a "
      "better fit to the width and shape model).")
    w("")
    old_ag = {r["word_id"]: r for r in pq.read_table(cfg.path_of("agreement") / "words.parquet").to_pylist()
              if r["method_b"] == "all"}
    new_ag = {r["word_id"]: r for r in res["agreement"] if r["method_b"] == "all"}

    def share(ag, ids):
        a = sum(ag[i]["n_a"] for i in ids if i in ag)
        return a, sum(ag[i]["n_same_family"] for i in ids if i in ag)

    a0, s0 = share(old_ag, rec)
    a1, s1 = share(new_ag, rec)
    w(f"All readers agree (L6 proxy) on those words: {_pct(s0, a0)} of {a0} positions before, "
      f"{_pct(s1, a1)} of {a1} after.")
    w("")
    w("## The other words")
    w("")
    same = diff = 0
    for wid, units in old_units.items():
        if wid in rec:
            continue
        a = {u["unit_id"] for u in units}
        b = {u["unit_id"] for u in new_units.get(wid, [])}
        same += a == b
        diff += a != b
    w(f"Words without recovered ink whose units are identical to L5: {_pct(same, same + diff)} ({diff} differ: "
      "the width and shape model is re-estimated with the new ink, which can move cuts elsewhere).")
    w("")
    n = _sheet(cfg, rc, res, old_units, readers, qdir / "examples.jpg")
    w(f"Examples (`{qdir.relative_to(cfg.root)}/examples.jpg`, {n} words with the most recovered ink): left L5 "
      "units, right L10 units with the recovered ink tinted magenta; outlines alternate green and orange per unit.")
    path = qdir / "report.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path
