# Voynich glyphs

Where every glyph of the Voynich Manuscript (Beinecke MS 408) lies on the page, down to the ink pixels,
and what each transliteration reads there.

- **Demo:** https://jprubio.com
- **Dataset (DOI):** https://doi.org/10.5281/zenodo.25249089
- **Dataset on Hugging Face:** https://huggingface.co/datasets/juanrubiop/voynich-glyphs

## What it is

The Voynich Manuscript has been transliterated several times, but the transliterations list glyphs as text.
They do not say where each glyph is on the page. This dataset links the two. Each glyph is a set of ink
pixels on the 2014 Yale digitisation, together with the label that each of three transliterations (ZL, GC
and RF) gives it. Writing that no transliteration covers, such as marginalia, labels and folio numbers, is
included with suggested labels.

The data covers all 234 page entries on 209 scans, foldouts included. For 99.0–99.1% of transcribed words,
depending on the transliteration, at least one glyph unit is found. Each of the remaining 1,123 words is
listed with the reason it has none. These coverage figures measure completeness, not whether each glyph
boundary or label is right.

No images are distributed. The scans are free to view and download from
[Yale Digital Collections](https://collections.library.yale.edu/catalog/2002046), and every coordinate refers to
the full-size scan of the page.

## What the dataset contains

| File | Rows | Contents |
|---|---:|---|
| `glyphs.parquet` | 924,276 | Glyphs in transcribed words: pixel mask, bounding box, reading direction and the reader's label |
| `free_glyphs.parquet` | 9,320 | Glyphs in writing that no transliteration covers (marginalia, labels, folio numbers) |
| `free_glyph_labels.parquet` | 5,000 | Suggested labels and votes for the free glyphs, plus held-out checks with known answers |
| `words.parquet` | 38,454 | Word boxes and outlines with the ZL, GC and RF readings aligned to each |
| `word_status.parquet` | 191,972 | Whether each word was segmented, and why not |
| `sources.parquet` | 1,187 | The source files: download URL, size, format and SHA-256 |
| `gaps.csv` | 1,123 | Transcribed words without glyph units, each with its reason |

Coordinates are pixels of the full-size scan, measured from the top-left corner. Masks are stored as
run-length codes over each word's region. Labels use the STA transliteration alphabet, with EVA alongside
for the suggested labels. The dataset card describes each column, how to decode the masks and how to join
the tables.

Loading a table:

```python
from datasets import load_dataset

glyphs = load_dataset("juanrubiop/voynich-glyphs", "glyphs", split="train")
```

The Parquet files can also be read directly with pandas or pyarrow after downloading the Zenodo archive.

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
