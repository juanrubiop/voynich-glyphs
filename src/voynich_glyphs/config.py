"""Configuration loading and hashing.

Every output row carries ``config_hash``: the SHA-256 of the canonical JSON
form of the parsed config, so formatting or comment changes do not alter it. Settings that only govern how a
step runs (parallelism, retries, timeouts, memory checks, spending caps, download politeness) or how a release is
labelled (licences, notices) are left out, so changing them does not invalidate finished builds.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_HASH_LEN = 16
# Dotted key paths left out of every hash. "**." matches at any depth; other paths start at the top of the hashed
# mapping. Only settings that cannot change a computed value belong here: a step must give byte-identical tables
# whatever their values (a run that stops at a budget cap records the unanswered calls as errors).
HASH_EXCLUDED = (
    "release",                                  # release labelling: licences, notices, private flag
    "fetch",                                    # download pacing and retries; files are verified by checksum
    "compute.gpu_memory_fraction",
    "build.heavy_lock", "build.min_available_gib", "build.memory_poll_seconds",
    "strokes.workers", "strokes.start_method",
    "**.budget", "**.max_workers", "**.max_retries", "**.timeout_s",
)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """``over`` on top of ``base``: mappings merge key by key, everything else (lists included) is replaced."""
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _excluded(path: tuple[str, ...]) -> bool:
    dotted = ".".join(path)
    return any(dotted == p or (p.startswith("**.") and (dotted == p[3:] or dotted.endswith("." + p[3:])))
               for p in HASH_EXCLUDED)


def hashed_part(obj: Any, path: tuple[str, ...] = ()) -> Any:
    """``obj`` without the HASH_EXCLUDED settings (list items share the path of their list)."""
    if isinstance(obj, dict):
        return {k: hashed_part(v, path + (str(k),)) for k, v in obj.items() if not _excluded(path + (str(k),))}
    if isinstance(obj, list):
        return [hashed_part(v, path) for v in obj]
    return obj


def hash_config(data: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(hashed_part(data)).encode("utf-8")).hexdigest()[:CONFIG_HASH_LEN]


@dataclass(frozen=True)
class Config:
    data: dict[str, Any]
    path: Path
    root: Path

    @classmethod
    def load(cls, path: str | Path, root: Path | None = None) -> Config:
        path = Path(path)
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        # ``extends: <file>`` (relative to this file): the base config with this file's keys merged on top.
        # The hash covers the merged result.
        base = data.pop("extends", None)
        includes = data.pop("include", [])
        if base is not None:
            data = deep_merge(cls.load(path.parent / base, root).data, data)
        # ``include: [<file>, ...]``: further fragments merged on top, in order (e.g. a generated page list).
        for inc in includes:
            with (path.parent / inc).open(encoding="utf-8") as fh:
                data = deep_merge(data, yaml.safe_load(fh))
        # Override a few physical frames without duplicating the inherited page catalogue.
        overrides = data.pop("page_overrides", {})
        if overrides:
            unknown = overrides.keys() - {p["folio"] for p in data["pilot"]}
            if unknown:
                raise ValueError(f"unknown page overrides: {sorted(unknown)}")
            if any("folio" in patch for patch in overrides.values()):
                raise ValueError("page_overrides cannot change the page key")
            data["pilot"] = [dict(p, **overrides.get(p["folio"], {})) for p in data["pilot"]]
        return cls(data=data, path=path.resolve(), root=(root or REPO_ROOT))

    @property
    def hash(self) -> str:
        return hash_config(self.data)

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def path_of(self, key: str) -> Path:
        """Absolute path for an entry of the ``paths`` section."""
        p = Path(self.data["paths"][key])
        return p if p.is_absolute() else self.root / p

    @property
    def pilot_folios(self) -> list[str]:
        return [p["folio"] for p in self.data["pilot"]]

    def page(self, folio: str) -> dict[str, Any]:
        for p in self.data["pilot"]:
            if p["folio"] == folio:
                return p
        raise KeyError(folio)

    def box_folio(self, folio: str) -> str:
        """Name of the folio's file in the box archive (differs for a few folios, e.g. f101r -> f101r1)."""
        return self.page(folio).get("box_folio", folio)

    def layer_version(self, layer: str) -> str:
        return self.data["project"]["layer_versions"][layer]
