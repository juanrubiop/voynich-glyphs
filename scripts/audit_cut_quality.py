"""Measure agreement and closed loops, and compare the saved side masks with the v3 snapshot."""

import argparse
from collections import Counter, defaultdict

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from scripts.compare_ring_glyphs import enclosed_ink_loop
from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.glyphs.faint_build import write_json


def pixel_partition(before, after):
    """Check S1 pixel ownership for one candidate and method, independent of order and crop frame."""
    rows = before + after
    x0, y0 = (min(r[f"region_{k}0"] for r in rows) for k in ("x", "y"))
    x1, y1 = (max(r[f"region_{k}0"] + r[f"region_{d}"] for r in rows) for k, d in (("x", "w"), ("y", "h")))

    def paint(parts):
        canvas = np.zeros((y1-y0, x1-x0), dtype=bool)
        for part in parts:
            h, w = part["region_h"], part["region_w"]
            ink = rle.decode(part["rle"], (h, w))
            x, y = part["region_x0"] - x0, part["region_y0"] - y0
            tile = canvas[y:y+h, x:x+w]
            if part["area"] != ink.sum() or (tile & ink).any():
                raise ValueError("Invalid area or duplicate pixel in the same partition")
            tile |= ink
        return canvas

    old, new = paint(before), paint(after)
    if not np.array_equal(old, new):
        raise ValueError("The partition changed S1 pixels")
    return int(old.sum())


def free_pixels(source, target):
    def groups(path):
        result = defaultdict(list)
        for r in pq.read_table(path).to_pylist():
            result[r["folio"], r["cand_id"], r["method"]].append(r)
        return result

    old, new = groups(source), groups(target)
    if old.keys() != new.keys():
        raise ValueError("Free candidate or method changed")
    counts = defaultdict(Counter)
    for k in old:
        c = counts[k[2]]
        c["candidate_pixels"] += pixel_partition(old[k], new[k])
        c["before"] += len(old[k])
        c["after"] += len(new[k])
    return dict(counts)


def unit_coverage(path, loci, readers):
    cols = ["word_id", "method", "reader_word_index"]
    keys = set()
    for b in pq.ParquetFile(path).iter_batches(columns=cols):
        for wid, rd, idx in zip(*(b[c].to_pylist() for c in cols), strict=True):
            if rd in readers:
                keys.add((rd, loci[wid, rd], idx))
    return keys


def proxies(directory, layer, folios):
    word_file = directory / ("l6/words.parquet" if layer == "l5" else f"{layer}/agreement.parquet")
    pages = defaultdict(Counter)
    a = pq.read_table(word_file, columns=["folio", "n_same_family", "n_a"], filters=[("method_b", "=", "all")])
    for r in a.to_pylist():
        pages[r["folio"]].update(agree=r["n_same_family"], positions=r["n_a"])
    cols = ["folio", "rle", "region_w", "region_h", "method", "label"]
    for batch in pq.ParquetFile(directory / layer / "units.parquet").iter_batches(columns=cols):
        mask = pc.and_(pc.equal(batch["method"], "RF"), pc.equal(batch["label"], "A1"))
        for row in batch.filter(mask).to_pylist():
            pages[row["folio"]].update(loops=int(enclosed_ink_loop(row)), a1=1)
    return {**{f: pages[f] for f in folios}, "target": sum((pages[f] for f in folios), Counter()),
            "all": sum(pages.values(), Counter())}


def verify(cfg):
    origin = Config.load(cfg.root / cfg["cut_quality"]["source_config"])
    base, out = origin.path_of("processed"), cfg.path_of("processed")
    readers = cfg["glyphs"]["readers"]
    cols = ["word_id", *[f"{rd.lower()}_locus_id" for rd in readers]]
    shared_loci = pq.read_table(base / "l2/words.parquet", columns=cols)
    if not pq.read_table(out / "l2/words.parquet", columns=cols).equals(shared_loci):
        raise ValueError("Reader links differ from the v3 snapshot")
    loci = {(r["word_id"], rd): r[f"{rd.lower()}_locus_id"] for r in shared_loci.to_pylist() for rd in readers}
    report = {"config_hash": cfg.hash, "source_config_hash": origin.hash, "layers": {}}
    for layer in ("l5", "l10", "l10_reviewed"):
        old, new = (unit_coverage(d / layer / "units.parquet", loci, readers) for d in (base, out))
        if old - new:
            raise ValueError(f"{layer}: {len(old - new)} v3 reader identities lost")
        result = {"covered": dict(Counter(k[0] for k in new)), "lost": len(old-new), "gained": len(new-old)}
        if layer != "l5":
            result["free"] = free_pixels(base / layer / "free_units.parquet", out / layer / "free_units.parquet")
        pages = cfg["cut_quality"]["rings"]["folios"]
        result["proxies"] = {name: proxies(directory, layer, pages) for name, directory in
                             (("before", base), ("after", out))}
        report["layers"][layer] = result
    path = cfg.path_of("qa") / "cut-quality.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, report)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    verify(Config.load(parser.parse_args().config))
