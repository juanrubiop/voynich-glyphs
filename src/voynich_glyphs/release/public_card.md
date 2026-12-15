# {title}

Version {version} ({release_date}). Creators: {creators_text}. Licence: {licence}.

{links_text}

{description}

The package records where each glyph lies on the 2014 Yale digitisation of the Voynich Manuscript (Beinecke
MS 408), down to the ink pixels, and which glyph each transliteration reads there. It covers {pages} page
entries on {scans} scans, including foldout panels and pages without a transliteration; {pages_with_glyphs}
of them carry glyph units (the others, such as the covers, have no writing that was segmented). It contains no images: the scans are
public at Yale Digital Collections (https://collections.library.yale.edu/catalog/2002046), and
`data/sources.parquet` gives the download URL and SHA-256 of each one.

## Files

| File | Rows | Contents |
|---|---:|---|
{files_table}

Column descriptions are in `schemas/`, one JSON file per table. `BUILD.json` lists the file sources and row
counts, and `MANIFEST.tsv` the SHA-256 of every file.

## Coordinates and masks

All coordinates are pixels of the full-size Yale scan of the page (`data/sources.parquet`, rows with
`source_id = S1` and `role = page_image`, joined on `folio`). The origin is the top-left corner of the
top-left pixel; x points right and y down. Foldout panels that share a scan (for example f67r1 and f67r2) use
the same scan's frame.

Each unit's mask covers the region `region_x0`, `region_y0`, `region_w`, `region_h`. `rle` holds COCO-style
uncompressed run lengths in column-major order, alternating background and ink and starting with
background:

```python
import numpy as np

def decode(rle, height, width):
    flat = np.zeros(height * width, bool)
    pos, ink = 0, False
    for run in rle:
        flat[pos:pos + run] = ink
        pos += run
        ink = not ink
    return flat.reshape((height, width), order="F")

mask = decode(row["rle"], row["region_h"], row["region_w"])  # pixel (r, c) is at x = region_x0 + c, y = region_y0 + r
```

## Labels and methods

`method` in `data/glyphs.parquet` names the segmentation: {methods}. ZL, GC and RF segment each word to
fit that reader's glyph sequence and carry its label as an STA code (`label`, split into `family` and
`member`). The three readers share the same ink, so the same pixels appear once per method. `cc` and
`cc_projection` are reader-independent baselines without labels.

For free writing, select `method = {free_method}` in `data/free_glyphs.parquet` ({free_units} units). Join
`data/free_glyph_labels.parquet` on `folio`, `cand_id` and `unit_id` with `origin = free`: {free_judged}
units were judged and {free_labelled} have a suggested STA label. These labels are model suggestions, kept
with their votes, and `verdict` can be uncertain. Rows with `origin = planted` are held-out controls with a
known answer.

## Coverage

A reader word counts as covered when at least one glyph unit carries its identity:

| Reader | Transcribed words | Words with units | Share |
|---|---:|---:|---:|
{coverage}

These figures are proxies for extraction completeness. They do not measure whether each glyph boundary or
label is correct. Weak or shared strokes, close neighbours, ring texts and the f101v fold remain difficult.

## How it was made

The scans were registered to the Voynichese Project's word boxes, ink was separated from the page, and
skeleton stroke graphs were extracted. Each word was then cut into glyphs along its reading direction to fit
each reader's glyph sequence, with geometric and shape costs. A vision model located writing that the first
pass missed. That ink was attached to words or kept as free units, and the model suggested labels for free
units. All steps are in the code repository, which rebuilds this package from the public scans and
transliterations; ink maps, stroke graphs and intermediate tables are left out here because the code
recreates them.

## Credits

- Images: Beinecke Rare Book & Manuscript Library, Yale University, MS 408 (Yale open access). When using
  the geometry, cite the folio and the Yale image ID.
- Transliterations: public domain (CC0) from voynich.nu (https://voynich.nu/transcr.html#links): René
  Zandbergen and Gabriel Landini (ZL 3b), Glen Claston (GC 2a), René Zandbergen (RF 1b), and Takeshi
  Takahashi and Jorge Stolfi (IT 2a).
- Word boxes: the Voynichese Project enhanced transcription, Copyright (C) 2014 The Voynichese Project,
  Apache License 2.0 (see `licences/`).
- `data/sources.parquet` also lists, for provenance only, the 2014 multispectral images of ten pages by The
  Lazarus Project and The Chester F. Carlson Center for Imaging Science at Rochester Institute of Technology.

## Licence and citation

Data: CC BY 4.0 (see `LICENSE.md`). Cite with `CITATION.cff`.
