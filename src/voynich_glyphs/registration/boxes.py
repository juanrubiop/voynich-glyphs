"""voynichese.com word boxes: loading and linking to IT words (SPEC section 3.3)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

from voynich_glyphs.config import Config
from voynich_glyphs.images import checked_path
from voynich_glyphs.textalign import AlignCosts, align


@dataclass
class Box:
    index: int         # word index in the XML
    x: float           # box frame coordinates (pixels of the older image the boxes were drawn on)
    y: float
    w: float
    h: float
    text: str          # Eva reading (IT, as voynichese has it)


@dataclass
class BoxFile:
    folio: str
    key: str
    frame_w: int
    frame_h: int
    boxes: list[Box]


def box_key(cfg: Config, folio: str) -> str:
    return f"{cfg['registration']['boxes']['member_dir']}/{cfg.box_folio(folio)}.xml"


def load_boxes(cfg: Config, folio: str) -> BoxFile | None:
    key = box_key(cfg, folio)
    if not (cfg.path_of("raw") / key).exists():
        return None
    root = ET.parse(checked_path(cfg, key)).getroot()
    if root.get("name") != cfg.box_folio(folio):
        raise ValueError(f"{key}: folio attribute {root.get('name')!r}")
    boxes = [Box(int(w.get("index")), float(w.get("x")), float(w.get("y")), float(w.get("width")),
                 float(w.get("height")), (w.text or "").strip()) for w in root.findall("word")]
    return BoxFile(folio, key, int(root.get("width")), int(root.get("height")), boxes)


def normalise(text: str, drop: str) -> str:
    return "".join(c for c in text if c not in drop)


def link_to_it(boxes: list[Box], it_words: list[dict], costs: AlignCosts, drop: str) -> list[int | None]:
    """For each box, the index of its IT word (in reading order) or None.

    Box readings are the IT words without unreadable marks, and label loci may come in another order.
    A monotone alignment is done first; boxes left unmatched are then paired with unmatched IT words of
    identical normalised text when the pairing is unique.
    """
    a = [normalise(b.text, drop) for b in boxes]
    b = [normalise(w["native_first"], drop) for w in it_words]
    link: list[int | None] = [None] * len(boxes)
    for op in align(a, b, costs):
        if op.kind == "1:1":
            link[op.a[0]] = op.b[0]
        elif op.kind != "unmatched":  # one box over several IT words or the reverse: keep the first pairing
            for i in op.a:
                link[i] = op.b[0]
    used = {j for j in link if j is not None}
    free_it: dict[str, list[int]] = {}
    for j, t in enumerate(b):
        if j not in used:
            free_it.setdefault(t, []).append(j)
    free_box: dict[str, list[int]] = {}
    for i, t in enumerate(a):
        if link[i] is None:
            free_box.setdefault(t, []).append(i)
    for t, idx in free_box.items():
        if len(idx) == 1 and len(free_it.get(t, [])) == 1:
            link[idx[0]] = free_it[t][0]
    return link
