# Reproducing the dataset

Most people only need the published data: https://doi.org/10.5281/zenodo.25249089 or
https://huggingface.co/datasets/juanrubiop/voynich-glyphs. This page is for those who want to rebuild it from
the public scans and transliterations, check it, or change the pipeline.

## What you need

- Linux with Python 3.12 or later. The pipeline is classical image processing; a GPU is not needed.
- About 7 GB for the Yale scans, and about 60 GB for intermediate outputs.
- About 20 GB of free memory for the heaviest steps (ink, strokes and glyph segmentation of the whole
  manuscript). The build scripts wait until that much is available.
- The answers bundle from the Zenodo record (`answers-bundle-v4.tar.gz`, 16 MB) if you want an exact rebuild
  without calling a model. See [Model steps](#model-steps).

## Setup

Dependencies are pinned in `pyproject.toml` and locked in `uv.lock`.

```bash
python3 -m venv .venv
.venv/bin/pip install uv
.venv/bin/uv sync --extra dev
.venv/bin/pre-commit install      # only if you will commit changes
```

## 1. Fetch the inputs

```bash
.venv/bin/python -m voynich_glyphs.sources --config configs/manuscript.yaml --only s1,transcriptions,boxes,reftools
.venv/bin/python -m voynich_glyphs.sources --config configs/manuscript.yaml --manifest-only
```

The first command downloads the full-size scans from Yale Digital Collections (IIIF), the ZL, GC, RF and IT
transliterations from voynich.nu, and the Voynichese Project word boxes into `data/raw/`. It also writes a
record for each file to `data/interim/`. Requests are throttled and retried, and partial files are resumed.
Every file is checked against its SHA-256 in `manifest/sources.lock.json`, and a mismatch stops the run. The
second command writes the source list (L0).

## 2. Rebuild

```bash
ANSWERS_BUNDLE=/path/to/answers-bundle-v4.tar.gz REBUILD_DEST=../voynich-rebuild \
    bash scripts/rebuild_manuscript_clean.sh
```

This clones the repository into `REBUILD_DEST` and links your `data/raw` read-only. It then copies the
download records from `data/interim/` (`l0`, `l0_manuscript` and `manuscript/l0`), restores the saved model
answers and runs every stage from the first build to v4. It ends by comparing every table with the one in
your checkout, byte for byte. To resume, pass a stage name as the first argument: `v1`, `refit`,
`modelboxes`, `v2`, `v2_l9`, `fill`, `v3`, `last`, `quality`, `v4` or `compare`. A model call that is not in
the bundle stops the stage rather than reaching a model.

**Status.** This route rebuilt all 263 tables and the v4 package byte for byte with no model calls. That test
used a clean clone with the original scans and download records. A rebuild that starts from a fresh download
has not been run end to end. The record folders above come from several fetch runs: the pilot fetch
(`--config configs/pilot.yaml`), the whole-manuscript scan fetch (`--whole-manuscript-s1`) and the S2
fetch. The commands in step 1 do not produce all of them yet.

## 3. Package

```bash
.venv/bin/python -m voynich_glyphs.release --config configs/manuscript_v4.yaml   # full package, every layer
.venv/bin/python -m voynich_glyphs.release.public --config configs/public.yaml   # the published subset
```

The first command packages every layer table with schemas, configs, QA and a datasheet, and refuses outputs
built with a different config. The second copies the published tables byte for byte from that package after
checking its manifest digest, which is pinned in `configs/public.yaml`. It also writes the dataset card,
`CITATION.cff` and a checksum manifest. To compare two builds file by file, run
`python -m voynich_glyphs.release.verify`.

## Model steps

A vision model was used for three tasks:

- deciding which leftover pieces of ink are writing, about 66,000 verdicts;
- placing 1,684 word boxes the registration could not fit (4% of all boxes);
- suggesting labels for writing that no transliteration covers, about 2,900 votes.

The answers bundle holds every saved answer. With it, the rebuild makes no model calls and reproduces the
published tables exactly. Without it, those stages call the configured model again (`model.backend` in the
configs). The answers will differ somewhat, and so will the free glyphs and their labels. The segmentation
of transcribed words into glyphs is classical and needs no model.

## Known differences in an outside rebuild

- **Download records.** See the status note under step 2.
- **Download times.** The source list records when each file was downloaded, so a fresh download changes
  `downloaded_at` in that table. Checksums, sizes and all geometry are unaffected.
- **S2 records.** The source list also catalogues the 2014 multispectral images of ten pages, which were used
  only for quality comparisons during development. Their records come from the S2 fetcher
  (`--config configs/pilot.yaml --only s2`), which downloads about 45 GB from the project's shared folder.
  Skip it unless you need those rows.

## Pipeline

All geometry is in the pixel frame of the full-size Yale scan of each page. The layers are separate commands,
`python -m voynich_glyphs.<module> --config <config>`, and each reads only from the layers below it. Every
output row carries the hash of the config that made it. Every threshold and parameter lives in `configs/`.

| Layer | Module | What it does |
|---|---|---|
| L0 | `sources` | Downloads and checksums the inputs; source list |
| transcriptions | `ivtff` | Parses the IVTFF transliterations; converts to EVA and STA |
| L1 | `registration` | Registers the word boxes to each scan; refits and model-placed boxes where the fit fails |
| L2 | `words` | Snaps boxes to ink and aligns the ZL, GC and RF words with each box |
| L3 | `ink` | Ink probability map per page; word masks at several thresholds |
| L4 | `strokes` | Skeleton stroke graphs per word |
| L5, L6 | `glyphs` | Cuts each word into glyphs to fit each reader's sequence; baselines; reader agreement |
| L9 | `coverage` | Model verdicts on ink left outside all glyphs |
| L10 | `recover` | Attaches recovered ink to words or keeps it as free glyph units |
| L11 | `labels` | Model-suggested labels for free units, checked against planted known glyphs |
| L8 | `release` | Packages and verifies the outputs |

The whole-manuscript builds are driven by `scripts/build_manuscript*.sh`. Each build after the first adds to
the previous one: v2 adds boxes and recovered ink, v3 faint words and review, and v4 the last missing words
and refined cuts.

To run the parser reference tests, compile IVTT and bitrans from the pinned sources (needs a C compiler):

```bash
.venv/bin/python -m voynich_glyphs.ivtff.reftools --config configs/pilot.yaml
.venv/bin/python -m pytest
```

Tests that need the downloaded data or the compiled tools are skipped when those are missing.

## Repository hygiene

Only code, configuration, schemas and documentation are committed. The pre-commit hooks and the `hygiene` CI
workflow block data, images, transliteration lines, secrets, personal information and commit e-mails that are
not GitHub no-reply addresses. Rules are under `[tool.voynich-hygiene]` in `pyproject.toml`. To accept a
reviewed false positive on one line, add `hygiene: allow` to it.
