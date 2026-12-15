"""Reconcile the order of complete IT loci with the word sequence in a fitted box file."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from voynich_glyphs.config import Config, hash_config
from voynich_glyphs.registration.boxes import normalise
from voynich_glyphs.registration.run_boxes import _it_words
from voynich_glyphs.schema import write_parquet
from voynich_glyphs.sources.http import sha256_file


def locus_links(box_texts, loci, types, circular, previous, ordered_types=()):
    """Find an exact, disjoint cover of the XML sequence by whole transcribed loci.

    Loci can change order. A circular locus can also change its start token.
    For equal isolated labels, use a configured ordered label column or the
    remaining exact pre-existing links. Fail on ambiguity or an incomplete cover.
    """
    options = {}
    for lid, words in loci.items():
        candidates = []
        rotations = range(len(words)) if types[lid] in circular else [0]
        for offset in rotations:
            rotated = words[offset:] + words[:offset]
            texts = [text for _, text in rotated]
            for i in range(len(box_texts) - len(texts) + 1):
                if box_texts[i:i + len(texts)] == texts:
                    candidates.append((i, [index for index, _ in rotated]))
        options[lid] = candidates

    links = {}
    while options:
        found = {}
        for lid, opts in options.items():
            free = [(i, ids) for i, ids in opts if all(i + k not in links for k in range(len(ids)))]
            if not free:
                raise ValueError(f"{lid}: no complete unclaimed XML run")
            options[lid] = free
            if len(free) == 1:
                found[lid] = free[0]
        if not found:
            # In a column of repeated isolated signs, the XML and IT preserve the
            # order of the column even when IT interleaves it with paragraph lines.
            for kind in ordered_types:
                group = [lid for lid in loci if types[lid] == kind]
                remaining = [lid for lid in group if lid in options]
                if not remaining:
                    continue
                positions = sorted({i for lid in remaining for i, _ in options[lid]})
                if len(positions) != len(remaining) or any(len(loci[lid]) != 1 for lid in remaining):
                    continue
                assigned = {lid: i for i, (lid, _) in links.items() if lid in group}
                assigned.update(zip(remaining, positions))
                if [assigned[lid] for lid in group] != sorted(assigned.values()):
                    continue
                pairs = {lid: (i, [loci[lid][0][0]]) for lid, i in zip(remaining, positions)}
                if all(pair in options[lid] for lid, pair in pairs.items()):
                    found.update(pairs)
            if not found:
                for lid, opts in options.items():
                    anchored = [(i, ids) for i, ids in opts if len(ids) == 1 and previous.get(i) == (lid, ids[0])]
                    if len(anchored) == 1:
                        found[lid] = anchored[0]
        if not found:
            raise ValueError(f"ambiguous XML identities for {list(options)}")
        for lid, (i, ids) in found.items():
            for k, index in enumerate(ids, i):
                if k in links:
                    raise ValueError(f"XML word {k} claimed by two IT loci")
                links[k] = (lid, index)
            del options[lid]
    if len(links) != len(box_texts):
        raise ValueError("the transcribed loci do not cover every existing XML word")
    return links


def relink_fitted(boxes, cfg):
    """Correct configured identities in place and return the model line groups requiring recounts."""
    spec = cfg["registration"]["assembly"]["relink_fitted"]
    it = _it_words(cfg)
    lines = pq.read_table(cfg.path_of("transcriptions") / "lines.parquet",
                          filters=[("reader", "=", cfg["registration"]["boxes"]["bridge_reader"])],
                          columns=["locus_id", "locus_type"]).to_pylist()
    types = {r["locus_id"]: r["locus_type"] for r in lines}
    drop = cfg["registration"]["boxes"]["link"]["drop_chars"]
    pages = defaultdict(list)
    for row in boxes:
        if row["box_source"] in spec["sources"] and row["folio"] in spec["folios"]:
            pages[row["folio"]].append(row)
    if set(pages) != set(spec["folios"]):
        raise ValueError("expected fitted boxes on every configured relink folio")
    for folio, rows in pages.items():
        rows.sort(key=lambda r: r["box_index"])
        loci = defaultdict(list)
        for word in it[folio]:
            text = normalise(word["native_first"], drop)
            # The XML omits words made entirely of unreadable signs.
            if text:
                loci[word["locus_id"]].append((word["word_index"], text))
        previous = {i: (r["it_locus_id"], r["it_word_index"]) for i, r in enumerate(rows)}
        links = locus_links([normalise(r["box_text"], drop) for r in rows], loci, types,
                            spec["circular_types"], previous, spec["ordered_labels"].get(folio, []))
        for i, row in enumerate(rows):
            row["it_locus_id"], row["it_word_index"] = links[i]
    return _relink_models(boxes, cfg, spec.get("reviewed_model_links", []))


def _relink_models(boxes, cfg, rules):
    changed = set()
    bridge = cfg["registration"]["boxes"]["bridge_reader"]
    for rule in rules:
        frame, source, reader = rule["frame"], rule["box_source"], rule["reader"]
        rows = [r for r in boxes if (r["folio"], r["box_source"], r["box_index"]) ==
                (frame, source, rule["box_index"])]
        if len(rows) != 1:
            raise ValueError(f"{frame}: expected one pinned model box for identity review")
        row, = rows
        old, new = rule["original"], rule["reviewed"]
        expected = (rule["s1_image_id"], rule["source_config_hash"], reader,
                    old["locus_id"], old["word_index"], old["text"])
        if (row["s1_image_id"], row["source_config_hash"], row.get("source_reader"),
                row["line_id"], row["source_word_index"], row["box_text"]) != expected:
            raise ValueError(f"{frame}: pinned model identity or spelling differs")
        for token in (old, new):
            words = pq.read_table(cfg.path_of("transcriptions") / "words.parquet", columns=["eva_first"],
                                  filters=[("folio", "=", row["transcription_folio"]), ("reader", "=", reader),
                                           ("locus_id", "=", token["locus_id"]), ("word_index", "=", token["word_index"])])
            if words["eva_first"].to_pylist() != [token["text"]]:
                raise ValueError(f"{frame}: reviewed word differs from the transcription")
        for r in boxes:
            if r["transcription_folio"] != row["transcription_folio"]:
                continue
            owner = ((r["source_reader"], r["line_id"], r["source_word_index"]) if r.get("source_reader") else
                     (bridge, r["it_locus_id"], r["it_word_index"]))
            if owner == (reader, new["locus_id"], new["word_index"]):
                raise ValueError(f"{frame}: reviewed model target already has a box")
        row["line_id"], row["source_word_index"] = new["locus_id"], new["word_index"]
        if reader == bridge:
            row["it_locus_id"], row["it_word_index"] = new["locus_id"], new["word_index"]
        # box_text records the prompt that produced this rectangle. L2 reads the corrected source identity.
        changed.add((frame, source))
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", type=Path, required=True, help="corrected reference for the placement diagnosis")
    args = parser.parse_args()
    cfg = Config.load(args.config)
    settings = cfg["registration"]["assembly"]["relink_fitted"]
    path = cfg.root / settings["reference"]
    if sha256_file(path) != settings["reference_sha256"]:
        raise ValueError("fitted reference differs from the v2 snapshot")
    baseline = pq.read_table(path)
    rows = baseline.to_pylist()
    relink_fitted(rows, cfg)
    # This intermediate is used to prepare the separately pinned placement source.
    # Its digest must be independent of that source's eventual output fingerprints.
    digest = hash_config({"relink": settings, "source_config_hash": baseline["config_hash"][0].as_py(),
                          "drop_chars": cfg["registration"]["boxes"]["link"]["drop_chars"],
                          "bridge": cfg["registration"]["boxes"]["bridge_reader"],
                          "words": sha256_file(cfg.path_of("transcriptions") / "words.parquet"),
                          "lines": sha256_file(cfg.path_of("transcriptions") / "lines.parquet")})
    for row in rows:
        row.update(config_hash=digest, layer_version=cfg.layer_version("l1"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(rows, baseline.schema, args.out, group_by="folio")


if __name__ == "__main__":
    main()
