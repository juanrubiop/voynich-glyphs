# voynich-glyphs

A reproducible dataset recording the writing of Beinecke MS 408 (the Voynich
manuscript) at the level of ink, pen strokes and glyph hypotheses, built by
scripts from checksummed source scans. Current release: 1.0.0, the whole
manuscript (see [Release 1.0.0](#release-100)).

No images or transcription files are distributed in this repository. Fetch
scripts download them from their original sources and verify them against a
checksum manifest.

## Development setup

Requires Python 3.12 or later. Dependencies are pinned in `pyproject.toml`
and locked in `uv.lock`.

```bash
python3 -m venv .venv
.venv/bin/pip install uv
.venv/bin/uv sync --extra dev            # CPU only
.venv/bin/uv sync --extra dev --extra gpu   # adds PyTorch built for CUDA 13.2
.venv/bin/pre-commit install
```

The pilot layers are classical image processing. The optional `gpu` extra
installs PyTorch for later layers; `compute.device` in the config selects
`auto`, `cuda` or `cpu`. Check the device with:

```bash
.venv/bin/python -m voynich_glyphs.compute --config configs/pilot.yaml
```

## Fetching sources (milestone M0)

```bash
.venv/bin/python -m voynich_glyphs.sources --config configs/pilot.yaml
```

Downloads the pilot pages' S1 images (Yale IIIF), the S2 multispectral files
(public Google Drive folder), the transcriptions (voynich.nu) and the
voynichese word boxes into `data/raw/`, then writes the L0 manifest to
`data/processed/l0/sources.parquet`. Requests are throttled per host, retried
with backoff and resumed from partial files. Every file is checked against
its SHA-256 pin in `manifest/sources.lock.json`; files without a pin are
pinned on first download, and a mismatch stops the run. Use `--only s1,s2`
to fetch a subset and `--manifest-only` to rebuild the manifest.

The fetch also pins the reference tools from voynich.nu (IVTT and bitrans C
sources, manuals and bitrans rule files), used as test oracles in M1.

## Transcription tables (milestone M1)

```bash
.venv/bin/python -m voynich_glyphs.ivtff --config configs/pilot.yaml
```

Parses the ZL, GC, RF and IT transliterations (IVTFF), converts every word to
Eva and STA with the bitrans rule files (a Python port of bitrans), and writes
`data/processed/transcriptions/lines.parquet` and `words.parquet` for the
pilot pages, plus `run.json` (conversion chains, round-trip and cross-check
results) and a QA report in `qa/transcriptions/report.md`.

To run the reference tests, compile IVTT and bitrans from the pinned sources
(needs a C compiler):

```bash
.venv/bin/python -m voynich_glyphs.ivtff.reftools --config configs/pilot.yaml
.venv/bin/python -m pytest
```

The reference tests compare the parser with IVTT and the bitrans port with
bitrans on the transcription files; they are skipped when the data or the
tools are missing.

## Registration and words (milestone M2)

```bash
.venv/bin/python -m voynich_glyphs.registration --config configs/pilot.yaml
.venv/bin/python -m voynich_glyphs.words --config configs/pilot.yaml
```

L1 registers the voynichese word boxes and every S2 image of the pilot pages
into the S1 pixel frame and writes the transforms, residuals and proxies to
`data/processed/l1/` (overlays in `qa/registration/`). L2 snaps the
registered boxes to ink and aligns the IT reading of each box with the ZL, GC
and RF words of the same line, writing `data/processed/l2/words.parquet`
(overlays and alignment exceptions in `qa/words/`). Registering S2 reads all
raw bands and takes about 15 minutes for the ten pages.

## Ink and strokes (milestone M3)

```bash
.venv/bin/python -m voynich_glyphs.ink --config configs/pilot.yaml
.venv/bin/python -m voynich_glyphs.strokes --config configs/pilot.yaml
```

L3 writes a continuous ink-probability map for every pilot page (16-bit PNG
in the S1 pixel frame, whole page) from S1 and, on the ten S2 pages, from
selected S2 bands resampled through L1, plus binarised masks per word region
at the configured thresholds (`data/processed/l3/`). L4 turns each word's
masks into skeleton graphs (nodes, edges with centreline, width and intensity
profiles, stroke hypotheses, persistence across a threshold sweep) in
`data/processed/l4/`. QA reports and pictures go to `qa/ink/` and
`qa/strokes/`.

## Glyph hypotheses and reader agreement (milestone M4)

```bash
.venv/bin/python -m voynich_glyphs.glyphs --config configs/pilot.yaml
```

L5 segments each word's stroke graph into glyph units, once per reader (the
reader's STA glyph sequence aligned by dynamic programming with width,
cut and shape terms, re-estimated over three passes) and twice without
readers (connected components; components split at projection minima).
L6 compares the readers' units per glyph position (geometry, STA family and
member). Outputs in `data/processed/l5/` and `data/processed/l6/`; sheets of
glyph units grouped by label, agreement maps and the report in `qa/glyphs/`.

## QA, release package and reproducibility (milestone M5)

```bash
.venv/bin/python -m voynich_glyphs.qa --config configs/pilot.yaml
.venv/bin/python -m voynich_glyphs.release --config configs/pilot.yaml
scripts/rebuild_clean.sh
.venv/bin/python -m voynich_glyphs.release.verify --config configs/pilot.yaml --other scratch/clean-rebuild
```

`voynich_glyphs.qa` regenerates every layer's QA report and pictures from the
stored outputs and writes `qa/index.md` (one row per page, provenance check).
`voynich_glyphs.release` packages all layer tables, maps, schemas, config,
checksum pins, QA and a datasheet into `data/release/` with a SHA-256
manifest; it refuses outputs built with another config. `rebuild_clean.sh` rebuilds
everything from a fresh clone of the committed code (reusing the pinned raw
inputs), and `release.verify` compares that build with this one file by file.

For the whole-manuscript v3 build, generate the local viewer and private package from
the saved layer outputs.

```bash
python -m voynich_glyphs.viewer.demo --config configs/manuscript_v3.yaml --viewer configs/viewer_manuscript_v3.yaml
python -m voynich_glyphs.release --config configs/manuscript_v3.yaml
```

Open `data/processed/manuscript_v3/demo/index.html` to inspect reviewed L10 ink and L11
suggestions. The package and its checksum manifest are under `data/processed/manuscript_v3/release/`.
The package datasheet describes its contents, checks and known limitations.

## Release 1.0.0

Version 1.0.0 publishes the whole-manuscript v4 build as data: where every glyph lies on the 2014 Yale scans
(pixel masks, boxes and reading direction), the label each transliteration gives it, suggested labels for
writing that no transliteration covers, the word boxes, the source list and the remaining gaps. It contains
no images; ink maps, stroke graphs and intermediate tables are left out because the code recreates them.

- Data and code archive (DOI): https://doi.org/10.5281/zenodo.25249089
- Data on Hugging Face: https://huggingface.co/datasets/juanrubiop/voynich-glyphs

```bash
python -m voynich_glyphs.release --config configs/manuscript_v4.yaml   # verified private package (all layers)
python -m voynich_glyphs.release.public --config configs/public.yaml   # the public subset, data/release/public/
```

`release.public` copies the selected tables byte for byte from the v4 package after checking the SHA-256 of
its manifest (pinned in `configs/public.yaml`), and writes the dataset card, `CITATION.cff`, `BUILD.json` and
a checksum manifest. Coverage figures in the card are proxies for extraction completeness, not accuracy.

To rebuild the manuscript from scratch, fetch the inputs with `configs/manuscript.yaml` (every file is checked
against `manifest/sources.lock.json`), then run `scripts/rebuild_manuscript_clean.sh`. With
`ANSWERS_BUNDLE` pointing at the answers bundle from the Zenodo record it replays the saved model answers and makes no
model calls; that rebuild reproduced all 263 tables and the v4 package byte for byte from the pinned inputs.

## Repository hygiene

Only publishable code, configuration, schemas and documentation are committed.
The pre-commit hooks (and the `hygiene` CI workflow, as a backstop) block:

- private working files and scratch space (`scratch/` is the place for
  experiments, notes and temporary outputs);
- anything under `data/`, generated QA reports, images, archives, array and
  table outputs, and IVTFF transcription lines;
- credentials and keys (detect-secrets, private-key detection);
- personal information: e-mail addresses outside an allowlist, absolute home
  directory paths, and the local machine and user identifiers;
- commit author e-mails that are not GitHub no-reply addresses.

Rules are configured under `[tool.voynich-hygiene]` in `pyproject.toml`.
To accept a reviewed false positive on one line, add the marker
`hygiene: allow` to that line. For secrets, update the baseline with
`detect-secrets scan --baseline .secrets.baseline`.

## Licence

Code: MIT (see `LICENSE`). Derived data: CC BY 4.0; the word boxes derived from the voynichese box files keep
their Apache-2.0 notice. Inputs: S1 scans courtesy of the Beinecke Rare Book & Manuscript Library, Yale
University, MS 408 (Yale open access); the ZL, GC, RF and IT transliterations are public domain / CC0
(voynich.nu).
