"""Draw a reproducible visual audit of the original L11 rejections."""

import argparse
import json
from random import Random

import pyarrow.parquet as pq

from voynich_glyphs.config import Config
from voynich_glyphs.labels import attachments, qa
from voynich_glyphs.labels.run import _crops, _key


def sample_checks(checks, counts, seed):
    """Sample candidate/recipient pairs within each original reason, then blind their order."""
    rng = Random(seed)
    selected = []
    for reason, count in sorted(counts.items()):
        eligible = sorted((r for r in checks if r["decision"] == "reject" and r["verdict"] == reason),
                          key=_key)
        if count > len(eligible):
            raise ValueError(f"{reason} has only {len(eligible)} eligible pairs, requested {count}")
        selected.extend(rng.sample(eligible, count))
    rng.shuffle(selected)
    return selected


def make_audit(cfg, lc, ac):
    l11 = cfg.path_of("processed") / "l11"
    checks = pq.read_table(l11 / "attachment_checks.parquet").to_pylist()
    chosen = sample_checks(checks, ac["sample"], ac["seed"])
    pairs = {_key(row): row for row in attachments.load_attachments(cfg, lc.data)}
    for row in chosen:
        pair = pairs[_key(row)]
        if (row["config_hash"] != cfg.hash or row["labels_config_hash"] != lc.hash
                or row["part_hash"] != pair["part_hash"]):
            raise ValueError(f"L11 check does not match the source part for {_key(row)}")
    directory = l11 / "qa" / "attachment-audit"
    directory.mkdir(exist_ok=True, parents=True)
    items = [dict(row, item=i, audit_config_hash=ac.hash) for i, row in enumerate(chosen, start=1)]

    def caption(row):
        return f"{row['item']:02d}   {row['folio']}", f"{row['cand_id'][:8]} / {row['word_id'][:8]}"

    for name, pad in ac["views"].items():
        style = {**lc.data, "attachments": {**lc["attachments"], "pad_px": pad}}
        crops = _crops(cfg, style, [pairs[_key(row)] for row in items])
        qa._sheets(directory, name, items, lambda r: crops[_key(r)], ac["sheet"], caption)
        if name == "sample" and "overview_columns" in ac["sheet"]:
            layout = {**ac["sheet"], "sheet_columns": ac["sheet"]["overview_columns"], "sheet_rows": len(items)}
            qa._sheets(directory, "overview", items, lambda r: crops[_key(r)], layout, caption)
    (directory / "sample.json").write_text(json.dumps(items, indent=2) + "\n")
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="pipeline config")
    parser.add_argument("--labels", required=True, help="source L11 config")
    parser.add_argument("--audit", required=True, help="sampling and sheet config")
    args = parser.parse_args()
    print(make_audit(Config.load(args.config), Config.load(args.labels), Config.load(args.audit)))


if __name__ == "__main__":
    main()
