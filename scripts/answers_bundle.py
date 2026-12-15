"""Bundle the saved model answers a build read (VOYNICH_ANSWER_LOG) into one archive restorable in place.

    python -m scripts.answers_bundle --bundle configs/answers_bundle.yaml --log answers.log [--root CLONE]

The archive also carries the configured extra files, the pinned review images and ANSWERS.tsv (path, size,
sha256 of every member).
"""

import argparse
import hashlib
import io
import re
import tarfile
from pathlib import Path

import yaml

KEY = re.compile(r"^[0-9a-f]{64}$")


def answer_paths(cfg: dict, log: Path, root: Path) -> list[str]:
    caches = [c.rstrip("/") for c in cfg["caches"]]
    out = set()
    for line in log.read_text().splitlines():
        p = Path(line)
        if not KEY.match(p.stem):
            raise ValueError(f"not a cache entry: {line}")
        rel = f"{p.stem[:2]}/{p.name}"
        inside = str(p.relative_to(root)) if p.is_relative_to(root) else ""
        owner = next((c for c in caches if inside.startswith(c + "/")), None)
        if owner is None:
            raise ValueError(f"answer outside the configured caches: {line}")
        out.add(f"{owner}/{rel}")
    return sorted(out)


def evidence_paths(cfg: dict, root: Path) -> list[str]:
    text = (root / cfg["evidence_from"]).read_text()
    return sorted(set(re.findall(r"source:\s*(data/\S+)", text)))


def build(cfg: dict, log: Path, root: Path, output: Path) -> dict:
    answers, files, evidence = answer_paths(cfg, log, root), sorted(cfg.get("files", [])), evidence_paths(cfg, root)
    members = answers + files + evidence
    missing = [m for m in members if not (root / m).is_file()]
    if missing:
        raise ValueError(f"{len(missing)} bundle members missing, e.g. {missing[:3]}")
    rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz", format=tarfile.PAX_FORMAT) as tar:
        for m in members:
            data = (root / m).read_bytes()
            rows.append(f"{m}\t{len(data)}\t{hashlib.sha256(data).hexdigest()}")
            info = tar.gettarinfo(root / m, arcname=m)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(data))
        index = ("path\tbytes\tsha256\n" + "\n".join(rows) + "\n").encode()
        info = tarfile.TarInfo("ANSWERS.tsv")
        info.size = len(index)
        tar.addfile(info, io.BytesIO(index))
    return {"answers": len(answers), "files": len(files), "evidence": len(evidence), "bytes": output.stat().st_size}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.bundle.read_text())
    root = a.root.resolve()
    print(build(cfg, a.log, root, a.output or (Path.cwd() / cfg["output"])))
