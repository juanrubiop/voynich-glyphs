"""Datasheet for the release package (SPEC section 9), filled with figures from the layer outputs."""

from __future__ import annotations

import pyarrow.parquet as pq

from voynich_glyphs.config import Config


def _count(cfg: Config, key: str, name: str | None = None) -> int:
    p = cfg.path_of(key) if name is None else cfg.path_of(key) / name
    return pq.read_metadata(p).num_rows if p.exists() else 0


def datasheet(cfg: Config, build: dict) -> str:
    pages = [p["folio"] for p in cfg["pilot"]]
    s2 = [p["folio"] for p in cfg["pilot"] if p.get("s2")]
    tr = {f["id"]: f for f in cfg["sources"]["transcriptions"]["files"]}
    lic = build["licences"]
    n = {
        "sources": _count(cfg, "l0_manifest"),
        "lines": _count(cfg, "transcriptions", "lines.parquet"),
        "twords": _count(cfg, "transcriptions", "words.parquet"),
        "boxes": _count(cfg, "registration", "boxes.parquet"),
        "s2img": _count(cfg, "registration", "s2_images.parquet"),
        "words": _count(cfg, "words", "words.parquet"),
        "maps": _count(cfg, "ink", "maps.parquet"),
        "masks": _count(cfg, "ink", "masks.parquet"),
        "graphs": _count(cfg, "strokes", "graphs.parquet"),
        "edges": _count(cfg, "strokes", "edges.parquet"),
        "units": _count(cfg, "glyphs", "units.parquet"),
        "positions": _count(cfg, "agreement", "positions.parquet"),
    }
    private = build["private"]
    out = f"""# Datasheet: {build['name']} {build['version']}

Built from commit `{build['git_commit']}` (committed {build['source_date']}){' (with uncommitted changes)' if build['git_dirty'] else ''},
config `{build['config']}` (hash `{build['config_hash']}`).
{'**Private build.** It contains material whose publication is not cleared (see Distribution). Do not share it.' if private else ''}

## Motivation

A reproducible record of the writing of Beinecke MS 408 (the Voynich manuscript) at the level of ink, pen
strokes and hypotheses about how strokes group into glyphs, without committing to one glyph inventory. The
transcriptions are carried as parallel, non-authoritative labels. This is the pilot: {len(pages)} pages
({', '.join(pages)}), {len(s2)} of them with multispectral images.

## Composition

All geometry is in the S1 pixel frame (Yale's full-size image of each page; origin at the top-left corner of
the top-left pixel, x right, y down). Every row carries `layer_version` and `config_hash`.

| layer | content | rows |
|---|---|---|
| L0 | source manifest: every input file with URL, SHA-256, size, format | {n['sources']} |
| transcriptions | ZL, GC, RF and IT parsed (IVTFF), with Eva and STA forms: lines / words | {n['lines']} / {n['twords']} |
| L1 | voynichese word boxes registered to S1; S2 images registered to S1 (transforms) | {n['boxes']} boxes, {n['s2img']} S2 images |
| L2 | word boxes snapped to ink, with the IT reading and the aligned ZL, GC and RF words | {n['words']} |
| L3 | ink-score maps (whole page, 16-bit PNG) and word-region masks (RLE) at three thresholds | {n['maps']} maps, {n['masks']} masks |
| L4 | stroke graphs per word, source, threshold and pruning: nodes, edges (centreline, width, intensity, persistence), stroke hypotheses | {n['graphs']} graphs, {n['edges']} edges |
| L5 | glyph units per word: each reader's STA sequence aligned to the stroke graph, and two baselines | {n['units']} |
| L6 | reader agreement per glyph position (geometry, STA family and member) | {n['positions']} |

Schemas with column descriptions are in `schemas/`. QA reports, pictures and notes are in `qa/` (start at
`qa/index.md`). `MANIFEST.tsv` lists every file with its SHA-256.

## Collection

- **S1:** Beinecke 2014 digitisation via Yale Digital Collections; the "full size original" TIFF of each page
  (uncompressed 8-bit RGB, same size as the IIIF maximum). Whether it is lossless relative to the 2014 masters
  is not known.
- **S2:** 2014 multispectral imaging (The Lazarus Project and the Chester F. Carlson Center for Imaging
  Science, RIT), public Google Drive folder: raw bands (16-bit), processed images, true colour.
- **Transcriptions:** ZL {tr['ZL']['version']}, GC {tr['GC']['version']}, RF {tr['RF']['version']} (STA1) and IT
  {tr['IT']['version']} from voynich.nu; IVTT and bitrans as test oracles.
- **Word boxes:** voynichese.com, Apache-2.0.
- Every file is pinned by SHA-256 (`manifest/sources.lock.json`) and verified before use. Images and
  transcription files are not part of this package; they are fetched by script.

## Processing

Each layer is rebuilt by a script from the layers below it; parameters are in the config. Methods, decisions
and their reasons are in `qa/notes/` and in the project specification's change log. In brief:

- **L1:** global box fit by template matching on a green-channel ink proxy, smooth-field line refinement and
  word refinement. S2 by SIFT homography plus a thin-plate residual field; bands by ECC.
- **L2:** page-wide assignment of ink components to boxes; reader alignment by edit distance with merges and
  splits.
- **L3:** per-page ink score = darkness density x colour gate (Mahalanobis distance from the parchment-ink
  colour segment).
- **L4:** skeleton graphs of each word's own ink (polygon and text band), stroke hypotheses by direction
  continuity, persistence over a threshold sweep.
- **L5:** dynamic-programming segmentation along a reading coordinate (line direction, arc length for
  circular text), with width, cut and shape terms re-estimated over three passes.

## Quality

There is no hand-annotated gold set. All quality figures are proxies (agreement, consistency, persistence),
never accuracy. See `qa/index.md`. Known limitations, among others:

- word boxes come from an older image set and are loose;
- convex-hull word polygons are coarse;
- red ink is partly suppressed in S1 ink maps;
- transmitted-light and deep-infrared S2 bands register weakly;
- circular and label text segments worse than paragraph text;
- geometric agreement between readers is partly built in;
- comparisons across hands are confounded with page type.

## Uses

Research on the script: stroke- and glyph-level shape analysis, comparison of transcriptions, inventory
discovery (phase 2). Not suitable as ground truth for training without independent checking.

## Distribution

{'Private build for the project owner only.' if private else 'Public release.'} Licence status:

- code: {lic['code']};
- derived data: {lic['data']};
- per-glyph labels from ZL/RF/GC: {lic['transcription_labels']};
- image-derived pictures: {lic['image_derived']}.

Not included: {', '.join(build['not_included'])}.

Required credit:

- Beinecke Rare Book & Manuscript Library MS 408;
- The Lazarus Project and The Chester F. Carlson Center for Imaging Science at Rochester Institute of
  Technology (S2);
- voynichese.com (Apache-2.0);
- transcriptions by R. Zandbergen, G. Landini, G. Claston, T. Takahashi, J. Stolfi.

## Rebuilding

With the raw inputs fetched (`python -m voynich_glyphs.sources`), run the layer commands in order (see the
project README). A clean checkout rebuilt this way is compared file by file with
`python -m voynich_glyphs.release.verify`.
"""
    return out


def manuscript_datasheet(cfg: Config, build: dict, out) -> str:
    """Describe the delivered S1 subset using counts from the packaged tables and coverage audit."""
    import csv

    def rows(name):
        return f"{build['tables'][f'tables/{name}.parquet']['rows']:,}"

    def reviewed_rows(name):
        with (out / f"qa/comparison_l10/{name}.csv").open() as stream:
            return [r for r in csv.DictReader(stream) if r["build"] == "l10_reviewed"]

    coverage = "\n".join(f"| {r['reader']} | {int(r['transcribed']):,} | {int(r['covered']):,} | "
                         f"{100 * float(r['coverage']):.2f}% |" for r in reviewed_rows("coverage"))
    free = reviewed_rows("free_writing")[0]
    tr = {r["id"]: r["version"] for r in cfg["sources"]["transcriptions"]["files"]}
    supplement = ""
    provenance = ""
    qa_description = "The QA index and reports describe the full upstream extraction."
    image_description = "This package contains the S1 ink, graphs and illustrations."
    if "composition" in cfg.data:
        supplement = ("\nThe `last_words/` stage tables preserve the supplementary stroke paths, original reader "
                      "positions, hypothesis sources and cut fingerprints. Join a stage unit to a final reader "
                      "unit by `unit_id`. The placement and gained-word inventories distinguish partial "
                      "sequences. Ring boundaries use the refitted partitions. Free-writing cuts use glyph "
                      "widths from the final page placements.\n")
        provenance = (" The original ink maps and stroke graphs retain the v3 hash. "
                      "The last-word evidence tables retain their side-build hash.")
        qa_description = ("The final pixel checks, ring and free-writing proxies are in `qa/v4-audit.json`. "
                          "The evidence used to classify the remaining words is in "
                          "`qa/comparison_l10/reviewed_gap_reasons.csv`.")
        image_description = ("The maps, geometry and glyph sheets use S1. One f17r marginal-word QA sheet "
                             "also shows the registered 365 nm image from the Lazarus Project and RIT.")
    return f"""# Beinecke MS 408 glyph dataset, manuscript {build['version']}

**Private build for the project owner.** The pipeline covers all {len(cfg.pilot_folios)} configured manuscript
page entries, including foldouts and canvases without a transcription. All coordinates refer to the full-size S1
image identified for that entry, in pixels from the top left, increasing rightwards and downwards.

## What the tables contain

| Directory in `tables/` | Contents in this package |
|---|---|
| `l0`, `transcriptions` | {rows('l0/sources')} source file records, {rows('transcriptions/lines')} parsed lines and {rows('transcriptions/words')} reader word records |
| `l1`, `l2` | {rows('l1/boxes')} registered word boxes and {rows('l2/words')} words with reader alignments and page metadata |
| `l3`, `l4` | {rows('l3/maps')} S1 ink maps, {rows('l3/masks')} region masks and {rows('l4/edges')} S1 stroke graph edges |
| `l5`, `l6` | {rows('l5/units')} baseline and reader glyph hypotheses and {rows('l6/positions')} pairwise reader positions. The faint-word fallback's decisions and local edges are in `l5/faint/`. |
| `l9` | {rows('l9/candidates')} candidate and control records from the pinned v2 coverage run, selected for these S1 frames |
| `l10`, `l11` | Recovery before review, including the first set of free units, suggested labels, controls and attachment votes |
| `l10_reviewed`, `l11_reviewed` | Reviewed word and free units, routed attachment masks, a reversible drawing archive and suggestions for the reviewed free units |
{supplement}
The three reader sequences share the same stroke geometry. The connected-component and projection-split methods
provide alternative units for the same ink. To count reviewed free glyph hypotheses, select `cc_projection`.
The build has {int(free['free_units']):,} such units plus {int(free['folio_number_units']):,} folio-number units.
Join reviewed L11 suggestions to the reviewed L10 units by `folio`, `cand_id` and `unit_id`, selecting `origin = free`.
A suggested STA member is available for {int(free['with_suggested_sta']):,} free units. The table retains
the verdict and votes, including uncertain judgments. Rows with `origin = planted` are held-out controls.

## Collection and processing

The 2014 Yale digitisation supplies the S1 coordinate frames. IT links registered boxes to the ZL, GC
and RF transliterations. The assembly combines fitted boxes, refits using writing on two pages, and
model-placed boxes on missing or poorly registered passages. L2 aligns reader words, allowing splits and
merges. L3 estimates ink colour and darkness. L4 extracts skeletons at multiple thresholds. L5 uses
reader sequences and geometric and shape costs to fit glyph boundaries. Curved reading coordinates and
local faint-word retries handle some difficult passages.

L9 records model judgments on candidate writing visible outside previous units. L10 adds recovered ink to
words or creates free units. L11 votes inform a second L10 pass that can keep, reassign or archive a mask.
The final L11 pass proposes labels for free writing. These proposals are model suggestions.
The ZL, GC and RF columns in the word tables retain their respective human readings.

## Coverage and limitations

A reader word counts as covered when at least one linked glyph unit carries its identity in reviewed L10.

| Reader | Transcribed words | Words with units | Share |
|---|---:|---:|---:|
{coverage}

Coverage, pixel conservation and reader agreement measure different proxies. They leave the identity and
boundaries of individual glyphs open. Weak or shared strokes, close neighbours, rings and the f101v fold
remain difficult. Inspect the remaining reader-word gaps in `qa/comparison_l10/missing_words.csv` with
`build = l10_reviewed`. {qa_description} Counts involving S2
in those reports refer to that extraction. {image_description}
The source manifest retains S2 catalogue entries and checksums for provenance. Full S2 images, derived maps,
registration tables and S2 graph and mask rows are excluded.

## Licences and attribution

- **Code** is distributed under the MIT licence in `LICENSE`.
- **Derived data** are licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
  Credit the voynich-glyphs project, identify the manuscript version and indicate changes.
- **S1** comes from Beinecke Rare Book & Manuscript Library, Yale University, MS 408, under Yale open access.
  Cite the folio and the S1 image ID when using its geometry. [Yale Digital Collections](https://collections.library.yale.edu/catalog/2002046)
- **Transliterations** from voynich.nu are public domain under CC0. Credit René Zandbergen and Gabriel Landini
  (ZL {tr['ZL']}), Glen Claston (GC {tr['GC']}), René Zandbergen (RF {tr['RF']}), and Takeshi Takahashi
  and Jorge Stolfi (IT {tr['IT']}). [Source files](https://voynich.nu/transcr.html#links)
- **Boxes derived from the Voynichese enhanced transcription** retain the Apache License, Version 2.0 notice.
  Copyright (C) 2014 The Voynichese Project. See `licences/voynichese-NOTICE.txt` and `licences/Apache-2.0.txt`.

Source scans, original transcription files, raw box XML and compiled reference tools are excluded.
The S2 metadata credits The Lazarus Project and The Chester F. Carlson Center for Imaging Science at
Rochester Institute of Technology.

## Reproduction and integrity

The extraction config hash is `{build['config_hash']}`. The release settings have their own hash,
`{build['release_config_hash']}`. The per-table schema, expected config hashes and released row counts are
in `BUILD.json`. The inherited L0 and transcription tables and the reused L9 masks retain their original
hashes.{provenance} The L10 and L11 tables carry separate recovery and label-policy hashes. Self-contained configs are
under `config/`, column definitions under `schemas/`, and raw input pins under `manifest/`. Map paths
in the L3 table are relative to the package root. `MANIFEST.tsv` records byte counts and SHA-256 digests.

With the saved extraction outputs present, run `python -m voynich_glyphs.release --config configs/{cfg.path.name}`
in the project checkout. The extraction stages and their input dependencies are recorded in
`scripts/build_{cfg.path.stem}.sh` and the {build['version']} build note. Package generation reads the saved judgments.
"""
