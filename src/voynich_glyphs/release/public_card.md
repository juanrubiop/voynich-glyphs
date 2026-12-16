# {title}

Version {version} ({release_date}). Creators: {creators_text}. Licence: {licence}.

{links_text}

{description}

The Voynich Manuscript has been transliterated several times, but a transliteration gives the glyphs as text.
It does not say where each glyph is on the page. This dataset links the two. Every glyph is a set of ink pixels
on the 2014 Yale digitisation, together with the label that each of three transliterations gives it:

- ZL, by René Zandbergen and Gabriel Landini;
- GC, by Glen Claston;
- RF, René Zandbergen's reference transliteration, version 1b. This is the version that Zandbergen's 2026
  word model (https://www.voynich.nu/wmod/) analyses.

Writing that no transliteration covers, such as marginalia, labels and folio numbers, is included with
suggested labels. The data covers {pages} page entries on {scans} scans, foldouts included; {pages_with_glyphs}
of them have glyphs.

No images are included. The scans are free from Yale Digital Collections
(https://collections.library.yale.edu/catalog/2002046). Recipe 3 below fetches any glyph's image directly from
Yale's image server.

## Start here

**Every glyph with its letter.** Use `data/glyphs.parquet` and keep the rows of one transliteration, for
example `method == "RF"` ({rf_glyphs} glyphs). The same ink appears up to five times, once for each way of
cutting the word:

| `method` | Rows | What it is |
|---|---:|---|
{methods_table}

The three readers can disagree about what a word says, so their cuts can differ. Pick one, or compare them.
`cc` and `cc_projection` cut the ink without reading it, by connected components and by splitting those at
gaps along the line. They have no labels.

**Letters in EVA.** Labels are STA codes, a detailed glyph alphabet. One row is one STA glyph, a connected
shape, and one STA glyph can stand for several EVA letters: `K1` is EVA `ch`, `G1` is `iin`, `U1` is `ckh` and
`U2` is `cth`, while `A1` is just `o`. So count EVA letters through the lookup, not by counting rows.
`data/sta_to_eva.csv` gives the EVA for each code, with counts showing how common each code is.

- EVA values written as `@NNN;` are IVTFF codes for rare glyphs that have no basic EVA letter.
- A few rare STA codes have no EVA rule; their EVA is left empty.

The labels follow the transliterations' alphabet, but the true character set of the manuscript is unknown.
The masks and the label-free cuts (`cc`, `cc_projection`) let you regroup the ink into other units, for
example the elements of a word model.

**Words and lines.** Join `data/words.parquet` on `word_id`. For each word it gives:

- its box and outline;
- its line (`line_id`, e.g. `f9v.1`) and its place in the line (`order_in_line`);
- each transliteration's reading in EVA (`zl_words`, `gc_words`, `rf_words`);
- the page's Currier language, hand and illustration type.

Inside a word, `position` gives the order of the glyphs.

**Seeing a glyph.** Every coordinate is a pixel of the full-size Yale scan of the page. Yale's IIIF image server
can return any rectangle of a scan. `data/sources.parquet` gives the server address for each page, in the rows
with `role == "iiif_info"`. See recipe 3.

**Writing outside the transliterations.** Use `data/free_glyphs.parquet` with `method == "{free_method}"`
({free_units} glyphs). Join it to `data/free_glyph_labels.parquet` (rows with `origin == "free"`) on `folio`,
`cand_id` and `unit_id`. Of these glyphs, {free_labelled} have a suggested label. The labels come from a vision
model and are suggestions, kept with their votes. `verdict` can also be `not_a_glyph`, `several_glyphs`,
`unsure` or `no_majority`.

**What is missing.** `data/gaps.csv` lists the {gaps} transcribed words that have no glyphs, each with the
reason. The two CSV files (`gaps.csv`, `sta_to_eva.csv`) are plain files; read them with
`pandas.read_csv`, from the download or with `huggingface_hub.hf_hub_download`.

## One glyph

This is the first glyph of folio 9v, EVA `f` in the word `fochor`, as stored in `data/glyphs.parquet` with
method RF:

| Column | Value | Meaning |
|---|---|---|
| `folio` | `f9v` | Page, named as in the transliterations; foldout panels add a number, e.g. `f67r1` |
| `word_id` | `74b05af7d5c9ddb4` | The word; join it to `data/words.parquet` |
| `method` | `RF` | Which transliteration's cut this is (see above) |
| `position` | `0` | Order of the glyph in the word, counted from 0 |
| `label`, `family`, `member` | `P2`, `P`, `2` | STA code, split into family (shape class) and member |
| `x_min`, `y_min`, `x_max`, `y_max` | `581, 487, 673, 616` | Bounding box in scan pixels; `x_max` and `y_max` are one past the last pixel |
| `region_x0`, `region_y0`, `region_w`, `region_h` | `569, 452, 210, 176` | The word's region, which the mask covers |
| `rle` | `[2185, 4, 169, …]` | The glyph's ink pixels in that region, as run lengths (see recipe 4) |
| `area` | `1363` | Number of ink pixels |
| `axis_dx`, `axis_dy`, `reading_mode` | `0.9997, -0.0247`, `line` | Reading direction used to cut the word; rings and curved text use other modes |
| `reader_word_index` | `0` | Which of the reader's words this glyph belongs to, when one box holds several |
| `recovered_px` | `0` | Ink pixels added from writing that the first pass missed |

The other columns (`edge_ids`, `threshold`, `cost`, `alt_cut_after`, hashes and versions) record how the cut
was made. You only need them to rebuild or audit the pipeline. The columns of every table are described in
`schemas/`.

## Recipes

These use pandas, numpy, requests and Pillow, and run from the unpacked dataset folder.

**1. Every glyph once, with EVA.**

```python
import pandas as pd

glyphs = pd.read_parquet("data/glyphs.parquet")
rf = glyphs[glyphs.method == "RF"]                    # one labelled copy of each glyph

eva = pd.read_csv("data/sta_to_eva.csv", keep_default_na=False).set_index("sta")["eva"]
rf = rf.assign(eva=rf.label.map(eva))
```

**2. A page in reading order.**

```python
words = pd.read_parquet("data/words.parquet")
words["line"] = words.line_id.str.rsplit(".", n=1).str[1].astype(int)

page = (rf[rf.folio == "f9v"]
        .merge(words[["word_id", "line", "order_in_line", "rf_words"]], on="word_id")
        .sort_values(["line", "order_in_line", "position"]))
```

**3. The image of a glyph, from Yale.**

```python
sources = pd.read_parquet("data/sources.parquet")
iiif = (sources[(sources.source_id == "S1") & (sources.role == "iiif_info")]
        .set_index("folio")["url"].str.removesuffix("/info.json"))

g = page.iloc[0]
box = f"{{g.x_min:.0f}},{{g.y_min:.0f}},{{g.x_max - g.x_min:.0f}},{{g.y_max - g.y_min:.0f}}"
url = f"{{iiif[g.folio]}}/{{box}}/full/0/default.jpg"      # open in a browser or download
```

**4. Only the glyph's ink.** The mask covers the word's region, so fetch that region and keep the masked
pixels:

```python
import io

import numpy as np
import requests
from PIL import Image

def decode(rle, height, width):
    flat = np.zeros(height * width, bool)
    pos, ink = 0, False
    for run in rle:
        flat[pos:pos + run] = ink
        pos += run
        ink = not ink
    return flat.reshape((height, width), order="F")

region = f"{{g.region_x0}},{{g.region_y0}},{{g.region_w}},{{g.region_h}}"
scan = Image.open(io.BytesIO(requests.get(f"{{iiif[g.folio]}}/{{region}}/full/0/default.png").content))
mask = decode(g.rle, g.region_h, g.region_w)           # True where the glyph's ink is
cutout = np.where(mask[..., None], np.asarray(scan.convert("RGB")), 255).astype(np.uint8)
Image.fromarray(cutout).save("glyph.png")
```

**5. Writing outside the transliterations, with suggested labels.**

```python
free = pd.read_parquet("data/free_glyphs.parquet").query("method == '{free_method}'")
labels = pd.read_parquet("data/free_glyph_labels.parquet").query("origin == 'free'")
free = free.merge(labels[["folio", "cand_id", "unit_id", "suggested_eva", "verdict"]],
                  on=["folio", "cand_id", "unit_id"], how="left")
```

**6. Glyph frequencies by Currier language.**

```python
by_language = (rf.merge(words[["word_id", "language"]], on="word_id")
                 .groupby("language").eva.value_counts().unstack(0))
```

## Files

| File | Rows | Contents |
|---|---:|---|
{files_table}

`BUILD.json` lists where each file comes from and its row count. `MANIFEST.tsv` gives the SHA-256 of every file.

## How good is it

A transcribed word counts as covered when at least one glyph carries its identity:

| Reader | Transcribed words | Words with glyphs | Share |
|---|---:|---:|---:|
{coverage}

Coverage measures completeness only. It does not check that each glyph's boundaries or label are right, and
boundaries can be wrong. A cut can shift by part of a glyph, especially around long gallows, ligatures,
touching neighbours or faint ink. In the example above, the `f` also takes the first `o`, and the following
cuts are shifted. Ring texts and the f101v fold are also hard. Check the cuts you rely on, for instance with
recipe 4. The free-writing labels are model suggestions.

## How it was made

The scans were registered to the Voynichese Project's word boxes. Ink was separated from the page and turned
into pen-stroke skeletons, and each word was cut into glyphs to fit each transliteration's glyph sequence.
That part is classical image processing. A vision model then had three tasks. It judged which leftover ink is
writing, placed word boxes where registration failed, and suggested labels for writing without a
transliteration. The code repository rebuilds this dataset from the public sources and explains how.

## Credits

- **voynich.nu.** René Zandbergen's website (https://www.voynich.nu) was the main reference and general
  source of information throughout this work. It covers the manuscript and its foliation, the
  transliterations and their history, the IVTFF format, the EVA and STA alphabets, and Currier's languages
  and hands.
- **Images.** Beinecke Rare Book & Manuscript Library, Yale University, MS 408 (Yale open access). When using
  the geometry, cite the folio and the Yale image ID (`data/sources.parquet`).
- **Transliterations.** Public domain (CC0), from voynich.nu (https://voynich.nu/transcr.html#links):
  René Zandbergen and Gabriel Landini (ZL 3b), Glen Claston (GC 2a), René Zandbergen (RF 1b), and Takeshi
  Takahashi and Jorge Stolfi (IT 2a). The STA-to-EVA rules come from the bitrans tool files on voynich.nu.
- **Word boxes.** The Voynichese Project enhanced transcription, Copyright (C) 2014 The Voynichese Project,
  Apache License 2.0 (see `licences/`).
- **Multispectral images.** `data/sources.parquet` also lists, for provenance only, the 2014 multispectral
  images of ten pages by The Lazarus Project and The Chester F. Carlson Center for Imaging Science at
  Rochester Institute of Technology.

## Licence and citation

Data: CC BY 4.0 (see `LICENSE.md`). Cite it with `CITATION.cff` or the DOI.
