"""Stage the public release on GitHub, Zenodo and Hugging Face. Nothing is made public here.

    python scripts/publish_public.py --config configs/public.yaml zip
    python scripts/publish_public.py --config configs/public.yaml github --owner OWNER [--snapshot DIR]
    ZENODO_TOKEN=... python scripts/publish_public.py --config configs/public.yaml zenodo [--sandbox]
    HF_TOKEN=... uv run --with huggingface_hub python scripts/publish_public.py --config configs/public.yaml \
        huggingface --owner OWNER

zip       packs the public data package into <paths.release>/<name>-<version>.zip (stored, fixed timestamps).
github    creates a PRIVATE repository OWNER/<public.code.repository> from the snapshot made by
          scripts/public_snapshot.py and pushes it. Make it public with `gh repo edit --visibility public`.
zenodo    creates an unpublished DRAFT with a reserved DOI and uploads the data zip, the code tarball and the
          files in public.zenodo_extras. Review and publish it on the Zenodo web page.
huggingface  creates a PRIVATE dataset repository OWNER/<name> and uploads the data package (README.md is
          the dataset card). Make it public in its settings.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from voynich_glyphs.config import Config  # noqa: E402

ZENODO = {False: "https://zenodo.org/api", True: "https://sandbox.zenodo.org/api"}
ZIP_DATE = (1980, 1, 1, 0, 0, 0)


def package_dir(cfg: Config) -> Path:
    pub = cfg["public"]
    return cfg.path_of("release") / f"{pub['name']}-{pub['version']}"


def make_zip(cfg: Config) -> Path:
    src = package_dir(cfg)
    out = src.parent / f"{src.name}.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(p for p in src.rglob("*") if p.is_file()):
            info = zipfile.ZipInfo(f"{src.name}/{path.relative_to(src).as_posix()}", date_time=ZIP_DATE)
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    print(f"data zip: {out}")
    return out


def zenodo_metadata(pub: dict, repository_url: str | None) -> dict:
    description = (f"<p>{pub['description']}</p><p>Files: <code>{pub['name']}-{pub['version']}.zip</code> holds "
                   "the data (Parquet tables, schemas, dataset card, checksums; CC BY 4.0). "
                   f"<code>{pub['name']}-code-{pub['version']}.tar.gz</code> is the code that builds it (MIT). "
                   "The answers bundle holds the saved model answers that let the code rebuild the data "
                   "without model calls.</p>")
    meta = {"upload_type": "dataset", "title": pub["title"], "version": pub["version"],
            "publication_date": pub["release_date"], "description": description,
            "creators": [{"name": creator} for creator in pub["creators"]], "access_right": "open",
            "license": pub["licence"].lower(), "keywords": pub["keywords"], "prereserve_doi": True}
    if repository_url:
        meta["related_identifiers"] = [{"identifier": repository_url, "relation": "isSupplementedBy",
                                        "resource_type": "software"}]
    return meta


def zenodo(cfg: Config, sandbox: bool, repository_url: str | None) -> None:
    import requests

    pub = cfg["public"]
    token = os.environ["ZENODO_TOKEN"]
    files = [package_dir(cfg).parent / f"{package_dir(cfg).name}.zip",
             cfg.path_of("release") / f"{pub['name']}-code-{pub['version']}.tar.gz",
             *(cfg.root / extra for extra in pub["zenodo_extras"])]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise SystemExit("missing files (run zip and scripts/public_snapshot.py first): " + ", ".join(missing))
    api, auth = ZENODO[sandbox], {"Authorization": f"Bearer {token}"}
    draft = requests.post(f"{api}/deposit/depositions", headers=auth, timeout=60,
                          json={"metadata": zenodo_metadata(pub, repository_url)})
    draft.raise_for_status()
    draft = draft.json()
    for path in files:
        with path.open("rb") as stream:
            requests.put(f"{draft['links']['bucket']}/{path.name}", data=stream, headers=auth,
                         timeout=3600).raise_for_status()
        print(f"uploaded {path.name}")
    doi = draft["metadata"].get("prereserve_doi", {}).get("doi")
    print(json.dumps({"draft": draft["links"]["html"], "reserved_doi": doi}, indent=2))


def github(cfg: Config, owner: str, snapshot: Path) -> None:
    repo = f"{owner}/{cfg['public']['code']['repository']}"
    subprocess.run(["gh", "repo", "create", repo, "--private", "--source", str(snapshot), "--remote", "origin",
                    "--push", "--description", cfg["public"]["title"]], check=True)
    print(f"private repository https://github.com/{repo}; publish with: gh repo edit {repo} --visibility public "
          "--accept-visibility-change-consequences")


def huggingface(cfg: Config, owner: str) -> None:
    from huggingface_hub import HfApi

    pub = cfg["public"]
    api, repo = HfApi(token=os.environ["HF_TOKEN"]), f"{owner}/{pub['name']}"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=package_dir(cfg),
                      commit_message=f"{pub['name']} {pub['version']}")
    print(f"private dataset https://huggingface.co/datasets/{repo}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    sub = ap.add_subparsers(dest="target", required=True)
    sub.add_parser("zip")
    gh = sub.add_parser("github")
    gh.add_argument("--owner", required=True)
    gh.add_argument("--snapshot", type=Path, help="snapshot repository (default: paths.release/code/<repository>)")
    zen = sub.add_parser("zenodo")
    zen.add_argument("--sandbox", action="store_true")
    zen.add_argument("--repository-url")
    hf = sub.add_parser("huggingface")
    hf.add_argument("--owner", required=True)
    args = ap.parse_args()
    cfg = Config.load(args.config)
    if args.target == "zip":
        make_zip(cfg)
    elif args.target == "github":
        github(cfg, args.owner, args.snapshot or cfg.path_of("release") / "code" / cfg["public"]["code"]["repository"])
    elif args.target == "zenodo":
        zenodo(cfg, args.sandbox, args.repository_url)
    else:
        huggingface(cfg, args.owner)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
