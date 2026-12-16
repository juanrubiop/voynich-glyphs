"""Public data release: glyph positions and labels taken from a verified private manuscript package.

    python -m voynich_glyphs.release.public --config configs/public.yaml

Reads only the private release package (L8). Checks the SHA-256 of its MANIFEST.tsv against the config, copies
the selected files byte for byte (each checked against that manifest) under public names, and writes the
dataset card (README.md, also the Hugging Face card), CITATION.cff, LICENSE.md, BUILD.json and MANIFEST.tsv
into paths.release/<name>-<version>/. No images, maps or stroke graphs are copied.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from voynich_glyphs.config import Config
from voynich_glyphs.sources.http import sha256_file

log = logging.getLogger(__name__)

# Hugging Face size categories (upper bounds of the row count of the default table).
SIZE_CATEGORIES = [(1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K"), (1_000_000, "100K<n<1M"),
                   (10_000_000, "1M<n<10M")]


class SourceMismatch(RuntimeError):
    pass


def read_manifest(package: Path, expected_sha256: str) -> dict[str, tuple[int, str]]:
    manifest = package / "MANIFEST.tsv"
    actual = sha256_file(manifest)
    if actual != expected_sha256:
        raise SourceMismatch(f"{manifest}: SHA-256 {actual}, config pins {expected_sha256}")
    with manifest.open(encoding="utf-8") as stream:
        return {row["path"]: (int(row["bytes"]), row["sha256"]) for row in csv.DictReader(stream, delimiter="\t")}


def copy_checked(package: Path, rel: str, dst: Path, manifest: dict[str, tuple[int, str]]) -> None:
    if rel not in manifest:
        raise SourceMismatch(f"{rel} is not in the source manifest")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(package / rel, dst)
    if (dst.stat().st_size, sha256_file(dst)) != manifest[rel]:
        raise SourceMismatch(f"{rel} differs from the source manifest")


def write_sta_eva(cfg: Config, out: Path) -> dict:
    """STA label -> EVA lookup from the pinned bitrans rules, with glyph counts per reader."""
    from voynich_glyphs.viewer.demo import sta_to_eva

    spec = cfg["public"]["sta_eva"]
    rules_cfg = Config.load(cfg.root / spec["rules_config"], root=cfg.root)
    archive = rules_cfg.path_of("raw") / rules_cfg["transcription_tables"]["rules_archive"]
    if sha256_file(archive) != spec["rules_sha256"]:
        raise SourceMismatch(f"{archive} differs from the pinned rules file")
    mapping = sta_to_eva(rules_cfg)
    glyphs = pq.read_table(out / "data/glyphs.parquet", columns=["method", "label"])
    counts = {reader: {row["values"]: row["counts"] for row in pc.value_counts(
        glyphs.filter(pc.equal(glyphs["method"], reader))["label"].drop_null()).to_pylist()}
        for reader in spec["readers"]}
    codes = sorted(set(mapping) | {code for per in counts.values() for code in per})
    path = out / spec["file"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sta", "family", "member", "eva", *(f"glyphs_{r.lower()}" for r in spec["readers"])])
        for code in codes:
            writer.writerow([code, code[0], code[1:], mapping.get(code, ""),
                             *(counts[r].get(code, 0) for r in spec["readers"])])
    return {"rules": rules_cfg["transcription_tables"]["rules_archive"], "rules_sha256": spec["rules_sha256"],
            "rows": len(codes), "codes_without_eva": sum(1 for c in codes if c not in mapping)}


def size_category(rows: int) -> str:
    for bound, name in SIZE_CATEGORIES:
        if rows < bound:
            return name
    return f"n>{SIZE_CATEGORIES[-1][0] // 1_000_000}M"


def _rows(path: Path) -> int:
    if path.suffix == ".parquet":
        return pq.read_metadata(path).num_rows
    with path.open(encoding="utf-8") as stream:
        return sum(1 for _ in csv.DictReader(stream))


def _entries(pub: dict) -> dict[str, str]:
    """Every data file of the package and its description, in card order."""
    entries = {name: entry["description"] for name, entry in pub["files"].items()}
    if "sta_eva" in pub:
        entries[pub["sta_eva"]["file"]] = pub["sta_eva"]["description"]
    return entries


def _stats(out: Path, pub: dict, package: Path) -> dict:
    files = {name: out / name for name in _entries(pub)}
    sources = pq.read_table(files["data/sources.parquet"], columns=["source_id", "role", "folio", "item_id"])
    pages = sources.filter(pc.and_(pc.equal(sources["source_id"], "S1"), pc.equal(sources["role"], "page_image")))
    glyphs = pq.read_table(files["data/glyphs.parquet"], columns=["method", "folio"])
    methods = {row["values"]: row["counts"] for row in pc.value_counts(glyphs["method"]).to_pylist()}
    free = pq.read_table(files["data/free_glyphs.parquet"], columns=["method"])
    labels = pq.read_table(files["data/free_glyph_labels.parquet"], columns=["origin", "suggested_sta"])
    free_rows = labels.filter(pc.equal(labels["origin"], "free"))
    with (package / pub["coverage_table"]).open(encoding="utf-8") as stream:
        coverage = [row for row in csv.DictReader(stream) if row["build"] == pub["coverage_build"]]
    return {
        "rows": {name: _rows(path) for name, path in files.items()}, "methods": methods,
        "free_units": pc.sum(pc.equal(free["method"], pub["free_method"])).as_py(),
        "free_labelled": pc.sum(pc.is_valid(free_rows["suggested_sta"])).as_py(),
        "free_judged": free_rows.num_rows, "pages": pages.num_rows,
        "scans": len(pc.unique(pages["item_id"])),
        "pages_with_glyphs": len(pc.unique(glyphs["folio"])),
        "coverage": coverage,
    }


def link_urls(pub: dict) -> dict[str, str]:
    """Release locations that are known: demo, code repository, DOI and Hugging Face dataset, as URLs."""
    links = pub.get("links") or {}
    urls = {"demo": links.get("demo"), "code": links.get("code"), "doi": links.get("doi") and f"https://doi.org/{links['doi']}",
            "huggingface": links.get("huggingface") and f"https://huggingface.co/datasets/{links['huggingface']}"}
    return {key: url for key, url in urls.items() if url}


def _card(pub: dict, stats: dict) -> str:
    names = list(_entries(pub))
    # The datasets library reads a repository's tables with one builder, so only the Parquet tables are configs;
    # the CSV files are plain files of the dataset.
    tables = [name for name in names if name.endswith(".parquet")]
    configs = [{"config_name": Path(name).stem, "data_files": name, **({"default": True} if i == 0 else {})}
               for i, name in enumerate(tables)]
    front = {"license": pub["licence"].lower(), "pretty_name": pub["title"],
             "tags": [word.lower().replace(" ", "-") for word in pub["keywords"]],
             "size_categories": [size_category(stats["rows"][names[0]])], "configs": configs}
    files = "\n".join(f"| `{name}` | {stats['rows'][name]:,} | {description} |"
                      for name, description in _entries(pub).items())
    coverage = "\n".join(
        f"| {row['reader']} | {int(row['transcribed']):,} | {int(row['covered']):,} | "
        f"{100 * float(row['coverage']):.2f}% |" for row in stats["coverage"])
    unknown = set(stats["methods"]) - set(pub["methods"])
    if unknown:
        raise ValueError(f"glyph methods without a card description: {sorted(unknown)}")
    methods = "\n".join(f"| `{name}` | {stats['methods'].get(name, 0):,} | {text} |"
                        for name, text in pub["methods"].items())
    template = resources.files("voynich_glyphs.release").joinpath("public_card.md").read_text(encoding="utf-8")
    labels = {"demo": "Demo", "code": "Code", "doi": "DOI", "huggingface": "Hugging Face"}
    links = " · ".join(f"{labels[key]}: {url}" for key, url in link_urls(pub).items())
    body = template.format(**pub, creators_text="; ".join(pub["creators"]), files_table=files, coverage=coverage,
                           links_text=links,
                           methods_table=methods, rf_glyphs=f"{stats['methods'].get('RF', 0):,}",
                           gaps=f"{stats['rows']['data/gaps.csv']:,}",
                           **{k: f"{v:,}" for k, v in stats.items() if isinstance(v, int)})
    return "---\n" + yaml.safe_dump(front, sort_keys=False, allow_unicode=True) + "---\n\n" + body


def _citation(pub: dict) -> str:
    authors = []
    for creator in pub["creators"]:
        family, _, given = (part.strip() for part in creator.partition(","))
        authors.append({"family-names": family, "given-names": given} if given else {"name": family})
    cff = {"cff-version": "1.2.0", "message": "If you use this dataset, please cite it as below.",
           "type": "dataset", "title": pub["title"], "version": pub["version"],
           "date-released": pub["release_date"], "license": pub["licence"], "authors": authors,
           "keywords": pub["keywords"], "abstract": pub["description"]}
    urls = link_urls(pub)
    if "code" in urls:
        cff["repository-code"] = urls["code"]
    if "doi" in urls:
        cff["doi"] = pub["links"]["doi"]
    if "huggingface" in urls:
        cff["url"] = urls["huggingface"]
    return yaml.safe_dump(cff, sort_keys=False, allow_unicode=True)


def _licence(pub: dict) -> str:
    return (f"# Licence\n\nThe data in this package are licensed under the Creative Commons Attribution 4.0 "
            f"International licence ({pub['licence']}): https://creativecommons.org/licenses/by/4.0/legalcode\n\n"
            "Word boxes in `data/words.parquet` derive from the Voynichese Project's enhanced transcription and "
            "keep its Apache License 2.0 notice (`licences/`). The transliterations behind the reader labels "
            "are public domain (CC0, voynich.nu). Positions refer to the 2014 digitisation of Beinecke MS 408 "
            "by the Beinecke Rare Book & Manuscript Library, Yale University (Yale open access).\n")


def write_package(cfg: Config, out: Path) -> None:
    pub = cfg["public"]
    package = cfg.path_of("source_package")
    manifest = read_manifest(package, pub["source_manifest_sha256"])
    for name, entry in pub["files"].items():
        copy_checked(package, entry["source"], out / name, manifest)
    for rel in pub["licence_files"]:
        copy_checked(package, rel, out / rel, manifest)
    schemas = {}
    for name in pub["files"]:
        if name.endswith(".parquet"):
            meta = pq.read_schema(out / name).metadata
            schema = f"schemas/{meta[b'schema_name'].decode()}.v{meta[b'schema_version'].decode()}.json"
            copy_checked(package, schema, out / schema, manifest)
            schemas[name] = schema
    generated = {pub["sta_eva"]["file"]: write_sta_eva(cfg, out)} if "sta_eva" in pub else {}
    stats = _stats(out, pub, package)
    (out / "README.md").write_text(_card(pub, stats), encoding="utf-8")
    (out / "CITATION.cff").write_text(_citation(pub), encoding="utf-8")
    (out / "LICENSE.md").write_text(_licence(pub), encoding="utf-8")
    source_build = json.loads((package / "BUILD.json").read_text(encoding="utf-8"))
    git = lambda *args: subprocess.run(["git", *args], cwd=cfg.root, capture_output=True, text=True,  # noqa: E731
                                       check=True).stdout.strip()
    build = {
        "name": pub["name"], "version": pub["version"], "release_date": pub["release_date"],
        "licence": pub["licence"], "config": cfg.path.name, "config_hash": cfg.hash,
        "source_date": datetime.fromtimestamp(int(git("show", "-s", "--format=%ct", "HEAD")),
                                              timezone.utc).isoformat(timespec="seconds"),
        "source_package": {"name": source_build["name"], "version": source_build["version"],
                           "config_hash": source_build["config_hash"], "manifest_sha256": pub["source_manifest_sha256"]},
        "files": {name: {"source": entry["source"], "schema": schemas.get(name), "rows": _rows(out / name)}
                  for name, entry in pub["files"].items()},
        "generated": generated,
    }
    (out / "BUILD.json").write_text(json.dumps(build, indent=2) + "\n", encoding="utf-8")
    rows = ["path\tbytes\tsha256"]
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "MANIFEST.tsv":
            rows.append(f"{path.relative_to(out).as_posix()}\t{path.stat().st_size}\t{sha256_file(path)}")
    (out / "MANIFEST.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def build(cfg: Config) -> Path:
    pub = cfg["public"]
    dest = cfg.path_of("release")
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"{pub['name']}-{pub['version']}"
    with TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp) / "package"
        stage.mkdir()
        write_package(cfg, stage)
        if out.exists():
            shutil.rmtree(out)
        stage.rename(out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stderr)])
    log.info("public package: %s", build(Config.load(args.config)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
