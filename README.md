# Voynich glyphs

Where every glyph of the Voynich Manuscript (Beinecke MS 408) lies on the page, down to the ink pixels,
and what each transliteration reads there.

- **Demo:** https://jprubio.com/?folio=f9v#voynich
- **Dataset (DOI):** https://doi.org/10.5281/zenodo.25249089
- **Dataset on Hugging Face:** https://huggingface.co/datasets/juanrubiop/voynich-glyphs

## What it is

The Voynich Manuscript has been transliterated several times, but the transliterations list glyphs as text.
They do not say where each glyph is on the page. This dataset links the two. Each glyph is a set of ink
pixels on the 2014 Yale digitisation, together with the label that each of three transliterations gives it:
ZL (René Zandbergen and Gabriel Landini), GC (Glen Claston) and RF (René Zandbergen's reference
transliteration, version 1b, which is the version his 2026 [word model](https://www.voynich.nu/wmod/)
analyses). Writing that no transliteration covers, such as marginalia, labels and folio numbers, is
included with suggested labels.

The data covers all 234 page entries on 209 scans, foldouts included. At least one glyph is found for
99.0–99.1% of transcribed words, depending on the transliteration; see
[How good is it](#how-good-is-it) for what that does and does not mean.

No images are distributed. The scans are free to view and download from
[Yale Digital Collections](https://collections.library.yale.edu/catalog/2002046), and every coordinate refers to
the full-size scan of the page.

## Using the dataset

Download the dataset from Zenodo (one zip) or Hugging Face. Both have the same layout: the tables in `data/`,
column descriptions in `schemas/`, and a checksum manifest. Each table can also be loaded straight from
Hugging Face:

```python
from datasets import load_dataset

glyphs = load_dataset("juanrubiop/voynich-glyphs", "glyphs", split="train").to_pandas()
```

The recipes below use pandas, numpy, requests and Pillow, and run from the unpacked dataset folder.

### Start here

**Every glyph with its letter.** Use `data/glyphs.parquet` and keep the rows of one transliteration, for
example `method == "RF"` (155,888 glyphs). The same ink appears up to five times, once for each way of
cutting the word:

| `method` | Rows | What it is |
|---|---:|---|
| `RF` | 155,888 | Cut to fit the RF reading; labelled |
| `ZL` | 155,998 | Cut to fit the ZL reading; labelled |
| `GC` | 155,756 | Cut to fit the GC reading; labelled |
| `cc` | 214,630 | Connected ink components; no labels |
| `cc_projection` | 241,964 | Components split at gaps along the line; no labels |
| `retained_word_ink` | 40 | Word ink left outside every glyph after a later refit; no labels |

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

**Writing outside the transliterations.** Use `data/free_glyphs.parquet` with `method == "cc_projection"`
(4,813 glyphs). Join it to `data/free_glyph_labels.parquet` (rows with `origin == "free"`) on `folio`,
`cand_id` and `unit_id`. Of these glyphs, 2,950 have a suggested label. The labels come from a vision
model and are suggestions, kept with their votes. `verdict` can also be `not_a_glyph`, `several_glyphs`,
`unsure` or `no_majority`.

**What is missing.** `data/gaps.csv` lists the 1,123 transcribed words that have no glyphs, each with the
reason. The two CSV files (`gaps.csv`, `sta_to_eva.csv`) are plain files; read them with
`pandas.read_csv`, from the download or with `huggingface_hub.hf_hub_download`.

### One glyph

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

### Recipes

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
box = f"{g.x_min:.0f},{g.y_min:.0f},{g.x_max - g.x_min:.0f},{g.y_max - g.y_min:.0f}"
url = f"{iiif[g.folio]}/{box}/full/0/default.jpg"      # open in a browser or download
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

region = f"{g.region_x0},{g.region_y0},{g.region_w},{g.region_h}"
scan = Image.open(io.BytesIO(requests.get(f"{iiif[g.folio]}/{region}/full/0/default.png").content))
mask = decode(g.rle, g.region_h, g.region_w)           # True where the glyph's ink is
cutout = np.where(mask[..., None], np.asarray(scan.convert("RGB")), 255).astype(np.uint8)
Image.fromarray(cutout).save("glyph.png")
```

**5. Writing outside the transliterations, with suggested labels.**

```python
free = pd.read_parquet("data/free_glyphs.parquet").query("method == 'cc_projection'")
labels = pd.read_parquet("data/free_glyph_labels.parquet").query("origin == 'free'")
free = free.merge(labels[["folio", "cand_id", "unit_id", "suggested_eva", "verdict"]],
                  on=["folio", "cand_id", "unit_id"], how="left")
```

**6. Glyph frequencies by Currier language.**

```python
by_language = (rf.merge(words[["word_id", "language"]], on="word_id")
                 .groupby("language").eva.value_counts().unstack(0))
```

### Files

| File | Rows | Contents |
|---|---:|---|
| `data/glyphs.parquet` | 924,276 | Glyph units in transcribed words: pixel mask, bounding box, reading direction and the reader's label |
| `data/free_glyphs.parquet` | 9,320 | Glyph units in writing that no transliteration covers (marginalia, labels, folio numbers) |
| `data/free_glyph_labels.parquet` | 5,000 | Model-suggested labels and votes for the free glyph units, plus held-out controls |
| `data/words.parquet` | 38,454 | Word boxes and polygons with the ZL, GC and RF readings aligned to each box |
| `data/word_status.parquet` | 191,972 | Per word and method: whether the segmentation succeeded, and why not |
| `data/sources.parquet` | 1,187 | Source scans and other inputs: URL, size, format and SHA-256 |
| `data/gaps.csv` | 1,123 | Transcribed reader words that have no glyph units, each with the reason |
| `data/sta_to_eva.csv` | 298 | Lookup from each STA glyph label to its EVA equivalent, with glyph counts per reader |

`BUILD.json` lists where each file comes from and its row count. `MANIFEST.tsv` gives the SHA-256 of every file.

### How good is it

A transcribed word counts as covered when at least one glyph carries its identity:

| Reader | Transcribed words | Words with glyphs | Share |
|---|---:|---:|---:|
| ZL | 39,026 | 38,666 | 99.08% |
| GC | 40,701 | 40,314 | 99.05% |
| RF | 38,525 | 38,149 | 99.02% |

Coverage measures completeness only. It does not check that each glyph's boundaries or label are right, and
boundaries can be wrong. A cut can shift by part of a glyph, especially around long gallows, ligatures,
touching neighbours or faint ink. In the example above, the `f` also takes the first `o`, and the following
cuts are shifted. Ring texts and the f101v fold are also hard. Check the cuts you rely on, for instance with
recipe 4. The free-writing labels are model suggestions.

## How it was made

The word boxes of the Voynichese Project were registered to each scan. Ink was then separated from the page,
and each word's ink was reduced to pen-stroke skeletons. Each word was cut into glyphs to fit each
transliteration's glyph sequence. This part is classical image processing.

A vision model then had three tasks. It judged which leftover ink is writing, and placed 1,684 word boxes (4%)
where the registration could not fit them. It also suggested labels for writing without a transliteration. These suggestions
are kept with their votes and marked as suggestions.

The code in this repository rebuilds the dataset from the public sources. Most users will not need it; see
[docs/REPRODUCE.md](docs/REPRODUCE.md) if you do.

## How to cite

> Rubio, J. P. (2026). *Voynich glyphs: glyph positions and labels for Beinecke MS 408* (Version 1.0.0)
> [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25249089

```bibtex
@dataset{rubio_2026_voynich_glyphs,
  author    = {Rubio, Juan Pablo},
  title     = {Voynich glyphs: glyph positions and labels for Beinecke MS 408},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25249089},
  url       = {https://doi.org/10.5281/zenodo.25249089}
}
```

GitHub's "Cite this repository" button gives the same reference from `CITATION.cff`.

## Sources and acknowledgements

This work rests on the following sources. Please credit them when you use the data.

- **voynich.nu.** René Zandbergen's website, [voynich.nu](https://www.voynich.nu), was our main reference and
  general source of information throughout this work. It covers the manuscript and its foliation, the
  transliterations and their history, the IVTFF file format, the EVA and STA alphabets, and Currier's
  languages and hands.
- **Manuscript images.** Beinecke Rare Book & Manuscript Library, Yale University, MS 408. 2014
  digitisation, [Yale Digital Collections](https://collections.library.yale.edu/catalog/2002046), under Yale's
  open-access policy. When you use the geometry, cite the folio and the Yale image ID (in `sources.parquet`).
- **Transliterations.** ZL 3b (René Zandbergen and Gabriel Landini), GC 2a (Glen Claston), RF 1b (René
  Zandbergen) and IT 2a (Takeshi Takahashi and Jorge Stolfi). All are public domain (CC0) and were obtained
  from [voynich.nu](https://voynich.nu/transcr.html#links).
- **Transliteration formats and tools.** The IVTFF file format, the EVA and STA alphabets, and the IVTT and
  bitrans reference tools, all from [voynich.nu](https://voynich.nu). The tools serve as test references.
- **Word boxes.** The enhanced transcription of the [Voynichese Project](http://www.voynichese.com),
  Copyright (C) 2014 The Voynichese Project, Apache License 2.0. Its notice ships with the data.
- **Multispectral images.** The Lazarus Project and the Chester F. Carlson Center for Imaging Science at
  Rochester Institute of Technology made 2014 multispectral images of ten pages. They were used only for
  quality comparisons during development and are not part of the dataset.

## Licence

Data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the word boxes keep their Apache 2.0 notice.
Code: MIT (see `LICENSE`).
