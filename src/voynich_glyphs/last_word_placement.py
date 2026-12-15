"""Locate unlinked v3 reader words from repeat-supported S1 proposals and cut unclaimed ink."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from voynich_glyphs.config import Config
from voynich_glyphs.coverage.llm import Judge
from voynich_glyphs.images import load_s1
from voynich_glyphs.registration.model_boxes import _check_plan_home
from voynich_glyphs.registration.model_geometry import consensus
from voynich_glyphs.registration.model_placement import BOX_SCHEMA, _votes
from voynich_glyphs.sources.http import sha256_file
from voynich_glyphs.textalign import AlignCosts
from voynich_glyphs.words.build import align_locus, word_id


def source_rows(cfg):
    p = cfg["last_word_placement"]
    rows = {}
    for frame, digest in p["source_sha256"].items():
        path = cfg.root / p["source_audit"] / f"{frame}.csv"
        if sha256_file(path) != digest:
            raise ValueError(f"{path}: placement source changed")
        with path.open() as fh:
            for r in csv.DictReader(fh):
                if r["config_hash"] != p["source_config_hash"] or r["frame"] != frame:
                    raise ValueError(f"{path}: placement source mismatch")
                r["word_index"] = int(r["word_index"])
                rows[frame, r["locus_id"], r["word_index"]] = r
    return rows


def after_anchor_view(rgb, anchor, p):
    x, y, xx, yy = anchor
    w, h = xx - x, yy - y
    pad_l, pad_r = p["pad_widths"]
    pad_t, pad_b = p["pad_heights"]
    a, b = max(0, math.floor(x - pad_l * w)), max(0, math.floor(y - pad_t * h))
    c, d = min(rgb.shape[1], math.ceil(xx + pad_r * w)), min(rgb.shape[0], math.ceil(yy + pad_b * h))
    tile = (a, b, c, d)
    pic = Image.new("RGB", (c - a, d - b + p["ruler_height"]), "white")
    pic.paste(Image.fromarray(rgb[b:d, a:c]))
    draw = ImageDraw.Draw(pic)
    for i in range(0, c - a, p["grid_px"]):
        draw.line((i, d - b, i, d - b + 3), fill="black")
        draw.text((i, d - b + 4), str(i), fill="black")
    buf = io.BytesIO()
    pic.save(buf, format="PNG")
    return tile, tuple(round(v - o) for v, o in zip(anchor, (a, b, a, b))), buf.getvalue()


def vote_boxes(judge, prompt, image, tile, ids, p, mc):
    def ask(repeat):
        reply = judge.ask(prompt, image, BOX_SCHEMA, repeat, 0.0)
        if reply["error"] == "dry_run":
            raise ValueError(f"No cached placement response for {reply['key']}")
        if reply["error"]:
            raise RuntimeError(f"Placement call failed: {reply['error']}")
        return _votes(reply["parsed"], tile, ids, repeat), reply["key"]

    with ThreadPoolExecutor(max_workers=p["max_workers"]) as pool:
        responses = list(pool.map(ask, range(p["repeats"])))
    grouped = {
        key: consensus([v for vs, _ in responses for i, v in vs if i == key], mc["min_iou"], mc["min_repeats"])
        for key in ids
    }
    return grouped, [k for _, k in responses]


def locate(cfg, baseline, targets, rows, out, *, cache_only=False):
    p = cfg["last_word_placement"]
    mc = Config.load(cfg.root / p["model_config"])["model_boxes"]
    if p["backend"] != "codex_exec" or not 1 <= p["max_workers"] <= 2:
        raise ValueError("Placement requires codex_exec with one or two workers")
    if not cache_only:
        _check_plan_home()
    judge_cfg = mc["judge"] | {
        "paths": {"cache": str(out / "cache")},
        "model": mc["judge"]["model"] | {"backend": p["backend"], "max_workers": p["max_workers"]},
    }
    judge = Judge(judge_cfg, cfg.root, dry_run=cache_only)
    found = {}
    for s in p["searches"]:
        frame, lid, i = s["frame"], s["locus_id"], s["word_index"]
        ref = rows[frame, lid, s["left_anchor"]]
        anchor = ast.literal_eval(ref["raw"])
        rgb = load_s1(baseline, frame)
        view = p["next_word_view"]
        tile, local, image = after_anchor_view(rgb, anchor, view)
        words = targets[s["source_reader"], lid]
        text = " ".join(f"{r['word_index']}={r['eva_first']}" for r in words)
        prompt = (
            f"{view['prompt']}\n{lid}: {text}\nAnchor {s['left_anchor']} is in {local}. "
            f"Return only ID {i}. Image area excluding ruler: {tile[2] - tile[0]} x {tile[3] - tile[1]}."
        )
        groups, references = vote_boxes(judge, prompt, image, tile, {i}, p, mc)
        group = groups[i]
        if group and group.box[0] >= anchor[2]:
            found[frame, lid, i] = {
                "raw": group.box,
                "reader": s["source_reader"],
                "origin": "codex_exec_native_followup",
                "references": references,
            }
    found.update(locate_crease(cfg, baseline, targets, judge, mc))
    return found, judge, mc


def crease_requests(cfg, baseline, targets, spec):
    p = cfg["last_word_placement"]
    frame, side = spec["frame"], spec["side"]
    sign = 1 if side == "right" else -1
    rgb = load_s1(baseline, frame)
    anchored = {}
    boxes = pq.read_table(
        baseline.path_of("words") / "words.parquet",
        filters=[("folio", "=", frame)],
        columns=["it_locus_id", "it_word_index", "x", "y", "w", "h"],
    ).to_pylist()
    for lid, ix in spec["targets"].items():
        index = ix - sign
        refs = [b for b in boxes if (b["it_locus_id"], b["it_word_index"]) == (lid, index)]
        if len(refs) != 1:
            raise ValueError(f"{frame} {lid} {index}: ambiguous anchor")
        r = refs[0]
        x, y, w, h = r["x"], r["y"], r["w"], r["h"]
        a = x - (p["crease_pad_widths"] * w if sign < 0 else 0)
        c = x + w + (p["crease_pad_widths"] * w if sign > 0 else 0)
        margin = h * p["crease_pad_heights"]
        anchored[lid] = ((x, y, x + w, y + h), (a, y - margin, c, y + h + margin))
    x0 = max(0, math.floor(min(q[1][0] for q in anchored.values())))
    y0 = max(0, math.floor(min(q[1][1] for q in anchored.values())))
    x1 = min(rgb.shape[1], math.ceil(max(q[1][2] for q in anchored.values())))
    y1 = min(rgb.shape[0], math.ceil(max(q[1][3] for q in anchored.values())))
    margin = p["next_word_view"]["ruler_height"]
    pic = Image.new("RGB", (x1 - x0 + margin * 2, y1 - y0 + margin), "white")
    pic.paste(Image.fromarray(rgb[y0:y1, x0:x1]))
    draw = ImageDraw.Draw(pic)
    for x in range(0, x1 - x0, p["next_word_view"]["grid_px"]):
        draw.text((x, y1 - y0), str(x), fill="black")
    for y in range(0, y1 - y0, p["next_word_view"]["grid_px"]):
        draw.text((x1 - x0, y), str(y), fill="black")
    prompt = [p["crease_prompt"], f"All target words are immediately {side} of their blue anchor."]
    for lid, (anchor, _) in anchored.items():
        local = [round(v - o) for v, o in zip(anchor, (x0, y0, x0, y0))]
        num = int(lid.rsplit(".", 1)[-1])
        draw.rectangle(local, outline="deepskyblue")
        draw.text((local[0], local[1]), str(num), fill="blue")
        it = targets["IT", lid]
        ix = spec["targets"][lid]
        prompt.append(
            f"ID {num}: anchor {it[ix - sign]['eva_first']!r} in {local}; seek {it[ix]['eva_first']!r}. "
            "Question marks indicate the fold. Use only its visible portion on this photograph."
        )
    data = io.BytesIO()
    pic.save(data, format="PNG")
    return (x0, y0, x1, y1), data.getvalue(), "\n".join(prompt), anchored


def locate_crease(cfg, baseline, targets, judge, mc):
    p = cfg["last_word_placement"]
    found = {}
    for spec in p["crease_views"]:
        frame = spec["frame"]
        tile, image, prompt, anchors = crease_requests(cfg, baseline, targets, spec)
        ids = {int(lid.rsplit(".", 1)[-1]): lid for lid in anchors}
        groups, references = vote_boxes(judge, prompt, image, tile, set(ids), p, mc)
        for key, lid in ids.items():
            group = groups[key]
            if not group:
                continue
            x, y, xx, yy = group.box
            a, b, c, d = anchors[lid][0]
            if (x >= c if spec["side"] == "right" else xx <= a) and (d - b) / 2 >= abs((y + yy) / 2 - (b + d) / 2):
                found[frame, lid, spec["targets"][lid]] = {
                    "raw": group.box,
                    "reader": "IT",
                    "origin": "codex_exec_crease_fragment",
                    "references": references,
                }
    return found


def locate_glyph_groups(cfg, baseline, targets, positions, judge, mc):
    p = cfg["last_word_placement"]
    strips = []
    margin = p["next_word_view"]["ruler_height"]
    specs = p["glyph_groups"]
    for s in specs:
        key = s["frame"], s["locus_id"], s["source_word_index"]
        x, y, xx, yy = bounds = tuple(round(v) for v in positions[key]["raw"])
        rgb = load_s1(baseline, key[0])
        strips.append((Image.fromarray(rgb[y:yy, x:xx]), bounds))
    width = max(im.width for im, _ in strips)
    height = sum(im.height + margin for im, _ in strips)
    pic = Image.new("RGB", (width + 2 * margin, height + margin), "white")
    draw = ImageDraw.Draw(pic)
    desc = [p["glyph_group_prompt"]]
    origins = []
    oy = 0
    for i, (s, (im, bounds)) in enumerate(zip(specs, strips)):
        key = s["frame"], s["locus_id"], s["source_word_index"]
        source = positions[key]["reader"]
        token = targets[source, key[1]][key[2]]["eva_first"]
        pic.paste(im, (0, oy))
        draw.text((width, oy), f"ID {i}", fill="black")
        segment = token[slice(*s["eva_slice"])]
        desc.append(f"ID {i}: word {token}, sought group {segment!r}, crop starts at sheet y={oy}.")
        origins.append(oy)
        oy += im.height + margin
    step = p["next_word_view"]["grid_px"]
    for y in range(0, height, step):
        draw.text((width + margin, y), str(y), fill="black")
    for x in range(0, width, step):
        draw.text((x, height), str(x), fill="black")
    buf = io.BytesIO()
    pic.save(buf, format="PNG")
    groups, references = vote_boxes(
        judge, "\n".join(desc), buf.getvalue(), (0, 0, width, height), set(range(len(specs))), p, mc
    )
    found = {}
    for i, (s, (im, (x, y, xx, yy))) in enumerate(zip(specs, strips)):
        group = groups[i]
        if not group:
            continue
        a, b, c, d = group.box
        oy = origins[i]
        if 0 <= a < c <= im.width and oy <= b < d <= oy + im.height:
            found[s["frame"], s["locus_id"], s["source_word_index"]] = (
                (math.floor(x + a), math.floor(y + b - oy), math.ceil(x + c), math.ceil(y + d - oy)),
                s,
                references,
            )
    return found


def reader_sequences(cfg, targets, inventory, reader, locus, index, partial):
    """Align the whole locus. Do not assign a word spanning two source tokens to either box alone."""
    result = {}
    links = []
    wc = cfg["words"]
    for rd in cfg["glyphs"]["readers"]:
        words = targets[rd, locus]
        mapping = align_locus(
            targets[reader, locus],
            words,
            AlignCosts.from_cfg(wc["align"]),
            reviewed_links=wc.get("reviewed_links", ()),
            reviewed_groups=wc.get("reviewed_groups", ()),
        )
        ids, kind, _ = mapping.get(index, ([], "", 0))
        if not ids or any((rd, locus, i) not in inventory for i in ids):
            continue
        if any(set(ids).intersection(other) for j, (other, _, _) in mapping.items() if j != index):
            continue
        labels, indices = [], []
        for i in ids:
            links.append((rd, locus, i))
            glyphs = words[i]["sta_glyphs"]
            if partial and "?" in words[i]["eva_first"]:
                # A reader's label count can include ink beyond the surviving fragment.
                # Preserve the physical placement without stretching those labels across it.
                continue
            labels.extend(glyphs)
            indices.extend([i] * len(glyphs))
        if labels and set(indices) == set(ids):
            result[rd] = (labels, indices, kind)
    return links, result


def grouped_components(mask, counts, min_px):
    """Match visually reviewed component counts in reading order, including detached marks."""
    from voynich_glyphs.glyphs.baseline import components

    parts = sorted(components(mask, min_px), key=lambda m: np.where(m)[1].min())
    if sum(counts) != len(parts) or any(n <= 0 for n in counts):
        return []
    grouped = []
    offset = 0
    for n in counts:
        grouped.append(np.logical_or.reduce(parts[offset : offset + n]))
        offset += n
    return grouped


def component_cuts(cfg, word, bounds, prob, foreign, sequences, counts):
    from voynich_glyphs.glyphs.faint_box import _edges
    from voynich_glyphs.glyphs.run import unit_record
    from voynich_glyphs.glyphs.segment import build
    from voynich_glyphs.last_word_cuts import unclaimed_components

    policy = cfg["last_word_cuts"]
    x, y, xx, yy = bounds
    threshold = policy["thresholds"][0]
    available = unclaimed_components(prob[y:yy, x:xx] >= threshold, foreign, policy)
    groups = grouped_components(available, counts, policy["min_component_px"])
    if not groups:
        return [], []
    variant = "codex_exec_partial_components"
    edges = _edges(cfg, word, (x, y, available), threshold, variant=variant)
    if not edges:
        return [], []
    graph = build(word["word_id"], x, y, available, edges, (1.0, 0.0))
    graph.mode = variant
    per_group = [
        [e["edge_id"] for e in edges if m[int(e["path_y"][0]) - y, int(e["path_x"][0]) - x]] for m in groups
    ]
    if not all(per_group):
        return [], []
    units = []
    for rd, (labels, indices, _) in sequences.items():
        if len(labels) != len(groups):
            continue
        for pos, (label, i, mask, eids) in enumerate(zip(labels, indices, groups, per_group)):
            u = unit_record(
                word["word_id"],
                word["folio"],
                graph,
                rd,
                pos,
                mask,
                label,
                i,
                None,
                eids,
                [],
                source="S1",
                threshold=threshold,
                version=cfg.layer_version("l5"),
                chash=cfg.hash,
            )
            u.update(locus_id=word[rd.lower() + "_locus_id"], hypothesis_source=variant)
            units.append(u)
    return units, edges


def set_positions(units, start):
    """Keep the original reader positions and fingerprint exactly what is published."""
    from voynich_glyphs.glyphs.faint_filter import cut_fingerprint

    groups = defaultdict(list)
    for u in units:
        u["position"] += start
        groups[u["method"]].append(u)
    for rd, group in groups.items():
        fp = cut_fingerprint(group)
        for u in group:
            u.update(
                cut_fingerprint=fp, unit_id=hashlib.sha256(f"{fp}|{rd}|{u['position']}".encode()).hexdigest()[:16]
            )


def unlinked_inventory(cfg, baseline):
    with (baseline.path_of("processed") / "comparison_l10/missing_words.csv").open() as fh:
        return {
            (r["reader"], r["locus_id"], int(r["word_index"])): r["reason"]
            for r in csv.DictReader(fh)
            if r["build"] == cfg["last_words"]["source_build"]
            and ("linked" in r["reason"] or r["reason"] == "reader word unmatched in locus alignment")
        }


def write_csv(path, rows, columns):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def review_sheet(cfg, baseline, frame, placements, claims, prob, out):
    """Show every placed word in S1 beside the corresponding available and claimed ink."""
    from voynich_glyphs.last_word_cuts import foreign_mask, unclaimed_components

    policy = cfg["last_word_cuts"]
    size = policy["gallery_width"], policy["gallery_height"]
    header = cfg["last_word_placement"]["next_word_view"]["ruler_height"]
    threshold = min(policy["thresholds"])
    rgb = load_s1(baseline, frame)
    words = {r["word_id"]: r for r in placements if r["folio"] == frame}
    sheet = Image.new("RGB", (4 * size[0], (len(words) + 1) * (size[1] + header) - size[1]), "white")
    draw = ImageDraw.Draw(sheet)
    for i, label in enumerate(
        ["Native S1", f"L3 at {threshold}", "Unclaimed components", "Previously assigned ink in red"]
    ):
        draw.text((i * size[0], 0), label, fill="black")
    for n, r in enumerate(words.values()):
        bounds = tuple(r[k] for k in ("x0", "y0", "x1", "y1"))
        x, y, xx, yy = bounds
        raw = rgb[y:yy, x:xx]
        mask = prob[y:yy, x:xx] >= threshold
        foreign = foreign_mask(claims, r["word_id"], bounds)
        available = unclaimed_components(mask, foreign, policy)
        owned = raw.copy()
        owned[mask & foreign] = np.round(raw[mask & foreign] * 0.45 + [100, 0, 20]).astype("uint8")
        top = header + n * (size[1] + header)
        draw.text((0, top), f"{r['locus_id']} / {r['source_word_index']}   {r['placement_source']}", fill="black")
        for i, im in enumerate(
            [raw, np.where(mask[:, :, None], raw, 255), np.where(available[:, :, None], raw, 255), owned]
        ):
            panel = Image.fromarray(im)
            panel.thumbnail(size, Image.Resampling.LANCZOS)
            sheet.paste(panel, (i * size[0], top + header))
    out.mkdir(exist_ok=True)
    sheet.save(out / f"{frame}-native-mask-claims.jpg")


def run(cfg, *, cache_only=False):
    from voynich_glyphs.registration.model_fill import placement_lock

    with placement_lock(cfg.path_of("processed") / "placement"):
        return _run(cfg, cache_only=cache_only)


def _run(cfg, *, cache_only):
    from voynich_glyphs.glyphs.faint_box import _page_map
    from voynich_glyphs.last_word_cuts import (
        fit_extent,
        foreign_mask,
        load_model,
        page_claims,
        select_cuts,
        _schema,
    )
    from voynich_glyphs.schema import load_schema, write_parquet

    baseline = Config.load(cfg.root / cfg["last_words"]["source_config"])
    p = cfg["last_word_placement"]
    out = cfg.path_of("processed") / "placement"
    out.mkdir(parents=True, exist_ok=True)
    records = source_rows(cfg)
    inventory = unlinked_inventory(cfg, baseline)
    targets = defaultdict(list)
    for r in pq.read_table(
        baseline.path_of("transcriptions") / "words.parquet",
        columns=["reader", "locus_id", "word_index", "eva_first", "sta_glyphs"],
        filters=[("locus_id", "in", list({key[1] for key in inventory}))],
    ).to_pylist():
        targets[r["reader"], r["locus_id"]].append(r)
    for group in targets.values():
        group.sort(key=lambda r: r["word_index"])
    positions, judge, mc = locate(cfg, baseline, targets, records, out, cache_only=cache_only)
    for frame, loci in p["reviewed"].items():
        for lid, ix in loci.items():
            for i in ix:
                rec = records[frame, lid, i]
                if not rec["raw"] or rec["result"] == "placed":
                    raise ValueError(f"{lid}/{i}: expected a previously rejected repeat consensus")
                positions[frame, lid, i] = {
                    "raw": ast.literal_eval(rec["raw"]),
                    "reader": rec["reader"],
                    "origin": "codex_exec_prior_consensus",
                    "references": [p["source_sha256"][frame]],
                }
    partial_extents = locate_glyph_groups(cfg, baseline, targets, positions, judge, mc)
    model = load_model(cfg, baseline)
    placements, candidates, paths = [], [], {}
    decisions = {
        key: p["dispositions"].get(
            key[1],
            (
                "binding obscures part of the word; no reproducible placement"
                if key[1].startswith("f101v.")
                else "source word lacks a repeat-supported physical position"
            ),
        )
        for key in inventory
    }
    for frame in sorted({k[0] for k in positions}):
        prob = _page_map(baseline.path_of("ink"), frame)
        claims = page_claims(baseline, frame)
        for (f, lid, ix), pos in sorted(positions.items()):
            if f != frame:
                continue
            bounds = tuple((math.floor if j < 2 else math.ceil)(v) for j, v in enumerate(pos["raw"]))
            x, y, xx, yy = bounds
            wid = word_id(frame, (x, y, xx - x, yy - y), "last_word_placement")
            partial = pos["origin"] == "codex_exec_crease_fragment"
            linked, seq = reader_sequences(cfg, targets, inventory, pos["reader"], lid, ix, partial)
            word = dict(word_id=wid, folio=frame, **{rd.lower() + "_locus_id": lid for rd in seq})
            foreign = foreign_mask(claims, wid, bounds)
            units, edges, outcomes = fit_extent(
                cfg, word, bounds, prob, foreign, seq, model, variant=pos["origin"]
            )
            part = partial_extents.get((f, lid, ix))
            if part:
                crop, spec, refs = part
                start, stop = spec["start"], spec["start"] + spec["count"]
                missing = {
                    rd: (labels[start:stop], indices[start:stop], kind)
                    for rd, (labels, indices, kind) in seq.items()
                    if outcomes[rd] != "candidate" and len(labels) >= stop and len(set(indices)) == 1
                }
                extra, extra_edges, why = fit_extent(
                    cfg,
                    word,
                    crop,
                    prob,
                    foreign_mask(claims, wid, crop),
                    missing,
                    model,
                    variant="codex_exec_partial_glyph_group",
                )
                if spec.get("component_counts"):
                    pending = {rd: v for rd, v in missing.items() if why[rd] != "candidate"}
                    more, more_edges = component_cuts(
                        cfg, word, crop, prob, foreign_mask(claims, wid, crop), pending, spec["component_counts"]
                    )
                    extra.extend(more)
                    extra_edges.extend(more_edges)
                    why.update({u["method"]: "candidate" for u in more})
                set_positions(extra, start)
                units.extend(extra)
                edges.extend(extra_edges)
                outcomes.update(why)
                pos["references"] = pos["references"] + refs
            candidates.extend(units)
            paths.update((e["edge_id"], e) for e in edges)
            for rd, locus, i in linked:
                placements.append(
                    dict(
                        folio=frame,
                        word_id=wid,
                        reader=rd,
                        locus_id=lid,
                        word_index=i,
                        x0=x,
                        y0=y,
                        x1=xx,
                        y1=yy,
                        source_reader=pos["reader"],
                        source_word_index=ix,
                        placement_source=pos["origin"],
                        source_refs="|".join(pos["references"]),
                        config_hash=cfg.hash,
                    )
                )
                decisions[rd, locus, i] = outcomes.get(
                    rd, "placed visible fragment; damaged reader sequence incomplete"
                )
        review_sheet(cfg, baseline, frame, placements, claims, prob, out / "qa")
    accepted = set(p["accepted_cuts"])
    kept = select_cuts(candidates, accepted)
    if {u["cut_fingerprint"] for u in kept} != accepted:
        raise ValueError("reviewed placement cuts changed")
    covered = {(u["method"], u["locus_id"], u["reader_word_index"]) for u in kept}
    for key in decisions:
        if key in covered:
            decisions[key] = "accepted"
        elif decisions[key] == "candidate":
            decisions[key] = "placed word; proposed cut unsupported on visual review"
    edge_ids = {eid for u in kept for eid in u["edge_ids"]}
    write_parquet(candidates, _schema(cfg), out / "proposals.parquet", group_by="folio")
    write_parquet(kept, _schema(cfg), out / "units.parquet", group_by="folio")
    write_parquet(
        [paths[eid] for eid in sorted(edge_ids)],
        load_schema(cfg.path_of("schemas") / "faint_box_edges.v1.json")[0],
        out / "edges.parquet",
        group_by="folio",
    )
    write_csv(
        out / "placements.csv",
        placements,
        [
            "folio",
            "word_id",
            "reader",
            "locus_id",
            "word_index",
            "x0",
            "y0",
            "x1",
            "y1",
            "source_reader",
            "source_word_index",
            "placement_source",
            "source_refs",
            "config_hash",
        ],
    )
    write_csv(
        out / "decisions.csv",
        [
            dict(reader=rd, locus_id=lid, word_index=i, reason=reason, config_hash=cfg.hash)
            for (rd, lid, i), reason in sorted(decisions.items())
        ],
        ["reader", "locus_id", "word_index", "reason", "config_hash"],
    )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache-only", action="store_true", help="Require a saved reply for every model request")
    args = parser.parse_args()
    print(run(Config.load(args.config), cache_only=args.cache_only))
