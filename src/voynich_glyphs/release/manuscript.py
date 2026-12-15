"""Select, validate and copy the S1 manuscript release from existing extraction outputs."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from voynich_glyphs.config import Config
from voynich_glyphs.qa.index import LAYER_TABLES
from voynich_glyphs.recover.run import recover_hash
from voynich_glyphs.schema import load_schema
from voynich_glyphs.sources.http import sha256_file


class StaleOutputs(RuntimeError):
    pass


def profile_for(cfg: Config) -> Config | None:
    path = cfg.path.with_suffix(".release.yaml")
    return Config.load(path, root=cfg.root) if path.is_file() else None


def _check(actual, expected, label):
    if actual != expected:
        raise StaleOutputs(f"{label}: expected {expected}, found {actual}")


def _runs(cfg, profile, paths):
    policies = {name: Config.load(cfg.root / path, root=cfg.root)
                for name, path in profile["policies"].items()}
    runs = {name: json.loads((path / "run.json").read_text()) for name, path in paths.items() if name != "l0"}
    assembly = cfg["registration"]["assembly"]
    base = Config.load(cfg.root / assembly["sources"][assembly["default_source"]]["config"], root=cfg.root)
    for key in ("l0_manifest", "transcriptions"):
        _check(cfg.path_of(key).resolve(), base.path_of(key).resolve(), key)

    expected = {name: {"config_hash": cfg.hash} for name in paths}
    composition = cfg.data.get("composition", {})
    upstream = {name: Config.load(cfg.root / path, root=cfg.root)
                for name, path in composition.get("sources", {}).items()}
    for name, source in upstream.items():
        _check(source.hash, composition["config_hashes"][name], f"{name} source config")
    for layer in composition.get("inherited_layers", []):
        expected[layer] = {"config_hash": upstream["v3"].hash}
        for rel, digest in composition["sha256"]["v3"].items():
            if Path(rel).parts[0] == layer:
                _check(sha256_file(cfg.path_of("processed") / rel), digest, rel)
    for name in ("l0", "transcriptions"):
        expected[name] = {"config_hash": base.hash}
    snapshot = runs["l9"]
    _check(snapshot["source"], cfg["build"]["l9_snapshot"], "L9 source pins")
    _check(snapshot["pages"], cfg.pilot_folios, "L9 pages")
    _check(snapshot["selected_for_config_hash"], cfg.hash, "L9 page selection")
    _check(sha256_file(paths["l9"] / "candidates.parquet"), profile["selected_candidates_sha256"], "L9 candidates")
    archive = {key: Config.load(cfg.root / path, root=cfg.root) for key, path in profile["l9_configs"].items()}
    expected["l9"] = {key: config.hash for key, config in archive.items()}

    for labels, recover in (("l11", "l10"), ("l11_reviewed", "l10_reviewed")):
        recovery = recover_hash(policies[recover].data)
        expected[recover]["recover_config_hash"] = recovery
        expected[labels].update(recover_config_hash=recovery, labels_config_hash=policies[labels].hash)
        _check(runs[recover]["l9_coverage_config_hash"], snapshot["coverage_config_hash"], recover)
        _check(runs[labels]["l10_source"], runs[recover], f"{labels} input run")
        inputs = ["run.json", "free_units.parquet"]
        if policies[labels]["attachments"].get("enabled", True):
            inputs.append("attachments.parquet")
        _check(sorted(runs[labels]["l10_input_sha256"]), sorted(inputs), f"{labels} input files")
        for file, digest in runs[labels]["l10_input_sha256"].items():
            _check(sha256_file(paths[recover] / file), digest, f"{labels} input {file}")
    review = runs["l10_reviewed"]["attachment_review"]
    _check(sha256_file(paths["l11"] / "attachment_checks.parquet"), review["table_sha256"], "L10 attachment review")
    comparison = runs["l11_reviewed"]["comparison"]
    comparison_file = Path(policies["l11_reviewed"]["comparison_dir"]) / "free_units.parquet"
    _check(comparison["input"], comparison_file.as_posix(), "reviewed L11 comparison input")
    _check(comparison["sha256"], sha256_file(cfg.path_of("processed") / comparison_file), "reviewed L11 comparison")
    for layer, run in runs.items():
        for key, value in expected[layer].items():
            _check(run[key], value, f"{layer}/run.json {key}")
    versions = {**cfg["project"]["layer_versions"], **{key: p["layer_version"] for key, p in policies.items()},
                "l9": archive["coverage_config_hash"]["layer_version"]}
    for layer in expected:
        expected[layer]["layer_version"] = versions[layer]
        if layer in runs and "layer_version" in runs[layer]:
            _check(runs[layer]["layer_version"], versions[layer], f"{layer} layer version")
    return expected, [cfg, base, *archive.values(), *policies.values(), *upstream.values()]


def _tables(profile, paths):
    for layer_name, _, name in LAYER_TABLES:
        layer = layer_name.lower()
        if layer == "l1" and name.startswith("s2_"):
            continue
        path = paths[layer]
        yield layer, (name if name else path.name), (path / name if name else path)
    for name in ("edges", "units", "words"):
        rel = f"faint/{name}.parquet"
        yield "l5", rel, paths["l5"] / rel
    for layer, names in profile["layers"].items():
        for name in names:
            rel = f"{name}.parquet"
            yield layer, rel, paths[layer] / rel


def _inspect_table(src, schema_dir, expected):
    file = pq.ParquetFile(src)
    schema = file.schema_arrow
    meta = schema.metadata
    schema_file = f"{meta[b'schema_name'].decode()}.v{meta[b'schema_version'].decode()}.json"
    _check(schema.equals(load_schema(schema_dir / schema_file)[0]), True, str(src))
    for batch in file.iter_batches(columns=list(expected)):
        for name, value in expected.items():
            _check(batch.column(name).unique().to_pylist(), [value], f"{src} {name}")
    return file, schema_file


def check_fresh(cfg, profile, paths):
    expected, _ = _runs(cfg, profile, paths)
    for layer, _, src in _tables(profile, paths):
        _inspect_table(src, cfg.path_of("schemas"), expected[layer])
    if "supplement" in profile.data:
        _check_supplement(cfg, profile["supplement"])


def _check_supplement(cfg, supplement):
    root = cfg.path_of("processed") / supplement["directory"]
    pins = cfg["composition"]["sha256"][supplement["source"]]
    for rel in (*supplement["tables"], *supplement["files"]):
        _check(sha256_file(root / rel), pins[rel], f"{root.name}/{rel}")
    return root


def _copy_supplement(cfg, supplement, out, inventory):
    root = _check_supplement(cfg, supplement)
    dest = out / "tables" / supplement["directory"]
    expected = {"config_hash": cfg["composition"]["config_hashes"][supplement["source"]],
                "layer_version": supplement["layer_version"]}
    # Last-word stage units append three provenance fields to the L5 schema.
    # Give package consumers the complete schema that goes with the Parquet metadata.
    schemas = out / "schemas"
    schemas.mkdir()
    _, base = load_schema(cfg.path_of("schemas") / "l5_units.v1.json")
    _, provenance = load_schema(cfg.path_of("schemas") / "last_word_provenance.v1.json")
    definition = dict(name="last_word_units", version="1", columns=base["columns"] + provenance["columns"])
    (schemas / "last_word_units.v1.json").write_text(json.dumps(definition, indent=2) + "\n")
    for rel in supplement["tables"]:
        dst = dest / rel
        schema_dir = schemas if Path(rel).stem == "units" else cfg.path_of("schemas")
        inventory[dst.relative_to(out).as_posix()] = _copy_table(root / rel, dst, schema_dir, expected, None)
    for rel in supplement["files"]:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, dest / rel)


def _copy_table(src, dst, schema_dir, expected, source):
    file, schema_file = _inspect_table(src, schema_dir, expected)
    schema = file.schema_arrow

    dst.parent.mkdir(parents=True, exist_ok=True)
    if source and "source" in schema.names:
        # Page-sized row groups bound memory when filtering the mixed S1/S2 ink and stroke tables.
        with pq.ParquetWriter(dst, schema) as writer:
            for index in range(file.num_row_groups):
                rows = file.read_row_group(index)
                selected = rows.filter(pc.equal(rows["source"], source))
                if len(selected):
                    writer.write_table(selected)
    else:
        shutil.copy2(src, dst)
    return {"schema": f"schemas/{schema_file}", "rows": pq.read_metadata(dst).num_rows, **expected}


def _copy_maps(cfg, out):
    maps = pq.read_table(out / "tables/l3/maps.parquet", columns=["path", "sha256"])
    for row in maps.to_pylist():
        rel = Path(row["path"])
        if rel.is_absolute() or ".." in rel.parts or rel.parts[0] != "maps":
            raise ValueError(f"invalid L3 map path {rel}")
        src, dst = cfg.path_of("ink") / rel, out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        _check(sha256_file(dst), row["sha256"], str(rel))


def _copy_qa(cfg, profile, paths, out):
    qa = cfg.path_of("qa")
    if not qa.is_dir():
        # Linked worktrees share data/ with the main checkout but do not share the generated qa/ directory.
        common = subprocess.check_output(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                         cwd=cfg.root, text=True).strip()
        qa = Path(common).parent / cfg["paths"]["qa"]
    if cfg.hash not in (qa / "index.md").read_text():
        raise StaleOutputs(f"{qa}/index.md belongs to a different pipeline")
    for pattern in profile["qa_files"]:
        for path in qa.glob(pattern):
            dest = out / "qa" / path.relative_to(qa)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
    for name in ("l11", "l10_reviewed", "l11_reviewed"):
        shutil.copytree(paths[name] / "qa", out / "qa" / name)

    comparison = cfg.path_of("processed") / "comparison_l10"
    dest = out / "qa/comparison_l10"
    dest.mkdir()
    comparison_cfg = Config.load(cfg.path_of("interim") / "live/comparison_l10.yaml")
    for name in ("coverage", "missing_words", "missing_loci", "sections", "free_writing"):
        path = comparison / f"{name}.csv"
        with path.open() as stream:
            for row in csv.DictReader(stream):
                _check(row["config_hash"], cfg.hash, str(path))
                _check(row["comparison_config_hash"], comparison_cfg.hash, str(path))
        shutil.copy2(path, dest / path.name)
    evidence = set()
    for name in profile.data.get("extra_comparisons", []):
        path = comparison / f"{name}.csv"
        with path.open() as stream:
            for row in csv.DictReader(stream):
                _check(row["config_hash"], cfg.hash, str(path))
                if row.get("sheet"):
                    evidence.add(row["sheet"])
        shutil.copy2(path, dest / path.name)
    pins = profile.data.get("comparison_evidence_sha256", {})
    _check(evidence, set(pins), "gap inventory evidence")
    for rel, digest in pins.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(comparison / rel, target)
        _check(sha256_file(target), digest, rel)
    (out / "config/comparison_l10.yaml").write_text(yaml.safe_dump(comparison_cfg.data, sort_keys=False))


def copy_outputs(cfg: Config, profile: Config, paths: dict, out: Path) -> dict:
    expected, configs = _runs(cfg, profile, paths)
    (out / "config").mkdir()
    # Store self-contained configs. Each can be loaded and hashed without following repository-relative includes.
    for config in configs:
        (out / "config" / config.path.name).write_text(yaml.safe_dump(config.data, sort_keys=False))
    (out / "config" / profile.path.name).write_text(yaml.safe_dump(profile.data, sort_keys=False))

    inventory = {}
    for layer, name, src in _tables(profile, paths):
        key = f"tables/{layer}/{name}"
        inventory[key] = _copy_table(src, out / key, cfg.path_of("schemas"), expected[layer],
                                     profile["source"] if layer in ("l3", "l4") else None)
    if "supplement" in profile.data:
        _copy_supplement(cfg, profile["supplement"], out, inventory)
    for name, path in paths.items():
        if name != "l0":
            shutil.copy2(path / "run.json", out / f"tables/{name}/run.json")
    faint = paths["l5"] / "faint/decisions.json"
    _check(json.loads(faint.read_text())["config_hash"], cfg.hash, str(faint))
    shutil.copy2(faint, out / "tables/l5/faint/decisions.json")
    if cfg["release"]["include_maps"]:
        _copy_maps(cfg, out)
    if cfg["release"]["include_qa"]:
        _copy_qa(cfg, profile, paths, out)
    shutil.copy2(cfg.root / "LICENSE", out / "LICENSE")
    shutil.copytree(cfg.root / "licences", out / "licences")
    return inventory
