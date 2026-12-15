"""Transcription targets, S1 registration tables and overlays for model-placed word boxes."""

from __future__ import annotations

import fcntl
import logging
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs.config import Config
from voynich_glyphs.registration.fit import coverage
from voynich_glyphs.registration.ink import ink_proxy
from voynich_glyphs.registration.model_geometry import Box, to_page
from voynich_glyphs.registration.run_boxes import PageResult, _overlay
from voynich_glyphs.schema import load_schema, write_parquet

if TYPE_CHECKING:
    from voynich_glyphs.registration.model_geometry import Placement

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Target:
    index: int                # page-wide prompt ID, stable across missed words and partial reruns
    locus_id: str
    word_index: int           # original index within the source reader's locus
    locus_type: str
    text: str                 # EVA, first reading
    reader: str
    sep_before: str = "space"
    clock_hint: str | None = None  # clock position recorded by the metadata reader on some circular diagrams


def load_targets(cfg: Config, folio: str, *, reader_loci: set[tuple[str, str]] | None = None) -> list[Target]:
    """Select the preferred reading per locus, or specified reader/locus pairs, in IVTFF token order."""
    tdir = cfg.path_of("transcriptions")
    readers = cfg["model_boxes"]["reader_priority"]
    filters = [("folio", "=", folio), ("reader", "in", readers)]
    lines = pq.read_table(tdir / "lines.parquet", filters=[("folio", "=", folio)],
                          columns=["locus_num", "locus_id", "reader", "locus_type", "comments"]).to_pylist()
    words = pq.read_table(tdir / "words.parquet", filters=filters,
                          columns=["locus_id", "reader", "word_index", "eva_first", "sep_before"]).to_pylist()
    by_locus = defaultdict(list)
    for word in words:
        by_locus[word["reader"], word["locus_id"]].append(word)
    targets = []
    used = set()
    clock_types = cfg["model_boxes"].get("clock_hint_types", {}).get(folio)
    clocks = {(l["locus_id"], l["locus_type"]): comment.strip()
              for l in lines if l["reader"] == cfg["words"]["metadata_reader"]
              if clock_types is None or l["locus_type"] in clock_types
              for comment in l["comments"] if re.fullmatch(r"(?:0?\d|1[0-2]):[0-5]\d", comment.strip())}
    offset = 0
    eligible = (l for l in lines if l["reader"] in readers)
    for line in sorted(eligible, key=lambda l: (l["locus_num"], readers.index(l["reader"]))):
        lid, reader = line["locus_id"], line["reader"]
        tokens = by_locus.get((reader, lid))
        start = len(targets)
        if reader_loci is not None:
            start = offset
            offset += len(tokens or [])
            if (reader, lid) not in reader_loci:
                continue
        elif lid in used:
            continue
        if not tokens:
            continue
        used.add(lid)
        for j, word in enumerate(sorted(tokens, key=lambda w: w["word_index"])):
            targets.append(Target(start + j, lid, word["word_index"], line["locus_type"],
                                  word["eva_first"], reader, word["sep_before"], clocks.get((lid, line["locus_type"]))))
    return targets


def _xywh(box: Box, width: int, height: int) -> tuple[float, float, float, float]:
    if to_page((0, 0, width, height), box) is None:
        raise ValueError(f"invalid S1 rectangle {box} in {width} x {height}")
    x, y, x1, y1 = box
    return x, y, x1 - x, y1 - y


def _median(scores: np.ndarray) -> float | None:
    valid = scores[~np.isnan(scores)]
    return float(np.median(valid)) if valid.size else None


def make_page(cfg: Config, folio: str, rgb: np.ndarray, targets: list[Target],
              placed: dict[int, Placement], model_label: str) -> PageResult:
    """Materialize only placed tokens. Each keeps its original source identity even across omissions."""
    height, width = rgb.shape[:2]
    selected = [t for t in targets if t.index in placed]
    if len(selected) != len(placed):
        raise ValueError(f"{folio}: placement does not match a unique transcription target")
    raw = [_xywh(placed[t.index].raw, width, height) for t in selected]
    refined = [_xywh(placed[t.index].refined, width, height) for t in selected]
    if len({tuple(round(v) for v in rect) for rect in refined}) != len(refined):
        raise ValueError(f"{folio}: repeated geometry would produce a duplicate L2 word_id")

    rc = cfg["registration"]
    ip, factor = rc["ink_proxy"], rc["refine_downsample"]
    if selected:
        ink = ink_proxy(rgb, ip["channel"], ip["blackhat_kernel_px"], factor)
        scores = coverage(ink, raw + refined, factor, rc["boxes"]["coverage_ring_px"])
        raw_scores, final_scores = np.split(scores, 2)
    else:
        raw_scores, final_scores = np.array([]), np.array([])
    common = {"folio": folio, "layer_version": cfg.layer_version("l1"), "config_hash": cfg.hash}
    lines = [t.locus_id for t in selected]
    line_rows = [dict(common, line_id=lid, n_boxes=count, dx=0., dy=0., field_dx=0., field_dy=0.,
                      score=None, accepted=False) for lid, count in Counter(lines).items()]
    box_rows = []
    for t, start, end, before, after in zip(selected, raw, refined, raw_scores, final_scores):
        is_it = t.reader == "IT"
        box_rows.append(dict(
            common, box_index=t.index, box_text=t.text, line_id=t.locus_id, source_reader=t.reader,
            source_word_index=t.word_index, it_locus_id=t.locus_id if is_it else None,
            it_word_index=t.word_index if is_it else None, votes=placed[t.index].votes,
            consensus_iou=placed[t.index].consensus_iou,
            frame_x=start[0], frame_y=start[1], frame_w=start[2], frame_h=start[3],
            x=end[0], y=end[1], w=end[2], h=end[3], line_dx=0., line_dy=0.,
            word_dx=end[0] - start[0], word_dy=end[1] - start[1], word_score=None, word_accepted=True,
            coverage_global=float(before), coverage_line=float(before), coverage_word=float(after),
        ))
    page_row = dict(common, box_source="vision_model", model=model_label, box_key=None,
                    frame_w=width, frame_h=height, s1_width=width, s1_height=height, scale=1., tx=0., ty=0.,
                    n_targets=len(targets), n_boxes=len(selected), n_lines=len(line_rows),
                    n_linked=sum(t.reader == "IT" for t in selected), global_score=None,
                    coverage_global_median=_median(raw_scores), coverage_line_median=_median(raw_scores),
                    coverage_word_median=_median(final_scores))
    return PageResult(folio, page_row, line_rows, box_rows, _overlay(rgb, raw, refined, lines, rc["qa"]))


def _link(path: Path, destination: Path) -> None:
    """Atomically point path at a relative destination. Called with the model tables' writer lock."""
    if path.is_symlink() and path.readlink() == destination:
        return
    staging = path.with_name(path.name + ".next")
    staging.unlink(missing_ok=True)
    staging.symlink_to(destination)
    staging.replace(path)


@contextmanager
def write_lock(cfg: Config):
    """Keep the multi-table L1 snapshot stable while publishing or rebuilding its downstream layers."""
    l1 = cfg.path_of("registration")
    l1.mkdir(parents=True, exist_ok=True)
    with (l1 / ".model-write.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def write_page(cfg: Config, page: PageResult) -> None:
    """Upsert one folio, publishing three validated Parquets together. Each config retains its latest set."""
    l1 = cfg.path_of("registration")
    qdir = cfg.path_of("qa") / "registration"
    qdir.mkdir(parents=True, exist_ok=True)
    tables = {"box_pages": ("l1_model_box_pages", [page.page_row]),
              "box_lines": ("l1_box_lines", page.line_rows), "boxes": ("l1_model_boxes", page.box_rows)}
    with write_lock(cfg):
        active = l1 / ".model-current"
        for name in tables:
            path = l1 / f"{name}.parquet"
            link_to = Path(active.name) / path.name
            if (path.exists() or path.is_symlink()) and (not path.is_symlink() or path.readlink() != link_to):
                raise ValueError(f"{path} already belongs to a different L1 writer")

        saved = l1 / ".model-sets" / cfg.hash
        saved.mkdir(parents=True, exist_ok=True)
        current = saved / "current"
        old = current.resolve() if current.exists() else None
        new = Path(tempfile.mkdtemp(prefix="snapshot-", dir=saved)).resolve()
        try:
            for name, (schema_name, rows) in tables.items():
                if any(r["config_hash"] != cfg.hash or r["folio"] != page.folio for r in rows):
                    raise ValueError(f"{name}: mismatched folio or config hash on publication")
                filename = f"{name}.parquet"
                old_rows = pq.read_table(old / filename).to_pylist() if old else []
                combined = [r for r in old_rows if r["folio"] != page.folio] + rows
                combined.sort(key=lambda r: (r["folio"], r.get("box_index", 0)))
                schema, _ = load_schema(cfg.path_of("schemas") / f"{schema_name}.v1.json")
                write_parquet(combined, schema, new / filename, group_by="folio")
            qset = qdir / ".model-sets" / cfg.hash
            qset.mkdir(parents=True, exist_ok=True)
            overlay_name = f"{page.folio}_boxes.jpg"
            staged_overlay = qset / f".{page.folio}_boxes.tmp.jpg"
            if not cv2.imwrite(str(staged_overlay), page.overlay,
                               [cv2.IMWRITE_JPEG_QUALITY, cfg["registration"]["qa"]["jpeg_quality"]]):
                raise OSError(f"could not write {staged_overlay}")
            for name in tables:
                path = l1 / f"{name}.parquet"
                _link(path, Path(active.name) / path.name)
            if active.is_symlink() and active.readlink() != current.relative_to(l1):
                log.warning("Activating model boxes for config %s. Previous tables retained under %s.",
                            cfg.hash, active.readlink())
            _link(current, Path(new.name))
            _link(active, current.relative_to(l1))
            staged_overlay.replace(qset / overlay_name)
            _link(qdir / active.name, qset.relative_to(qdir))
            _link(qdir / overlay_name, Path(active.name) / overlay_name)
        finally:
            # Leave an already-committed generation intact even if overlay publication failed.
            if new != current.resolve():
                shutil.rmtree(new)
        if old is not None:
            shutil.rmtree(old)
