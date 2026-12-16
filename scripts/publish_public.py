"""Stage the public release on GitHub, Zenodo and Hugging Face. Nothing is made public here.

    python scripts/publish_public.py --config configs/public.yaml zip
    python scripts/publish_public.py --config configs/public.yaml github --owner OWNER [--snapshot DIR]
    python scripts/publish_public.py --config configs/public.yaml zenodo-draft [--sandbox]
    python scripts/publish_public.py --config configs/public.yaml zenodo-upload
    uv run --with huggingface_hub python scripts/publish_public.py --config configs/public.yaml \
        huggingface --owner OWNER

Tokens: ZENODO_TOKEN and HF_TOKEN from the environment, else from ~/.zenodo_token and ~/.huggingface_token.

zip            packs the public data package into <paths.release>/<name>-<version>.zip (stored, fixed timestamps).
github         pushes the snapshot made by scripts/public_snapshot.py to OWNER/<public.code.repository>. A new
               repository is created PRIVATE; an existing one gets the snapshot's new commit (fast-forward only).
               Make it public with `gh repo edit --visibility public`.
zenodo-draft   creates an unpublished DRAFT with a reserved DOI and records it in <paths.release>/zenodo-draft.json.
               Put the DOI in public.links.doi and rebuild the package before uploading.
zenodo-upload  sets the draft's metadata and uploads the data zip, the code tarball and public.zenodo_extras.
               Refuses if the package card does not carry the draft's DOI. Publish on the Zenodo web page.
huggingface    creates a PRIVATE dataset repository OWNER/<name> and uploads the data package (README.md is the
               dataset card). Make it public in its settings.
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
from voynich_glyphs.release.public import link_urls  # noqa: E402

ZENODO = {False: "https://zenodo.org/api", True: "https://sandbox.zenodo.org/api"}
ZIP_DATE = (1980, 1, 1, 0, 0, 0)
TOKEN_FILES = {"ZENODO_TOKEN": "~/.zenodo_token", "HF_TOKEN": "~/.huggingface_token"}


def token(name: str) -> str:
    """The token from the environment, else from its file in the home directory (mode 600)."""
    if os.environ.get(name):
        return os.environ[name]
    path = Path(TOKEN_FILES[name]).expanduser()
    if not path.is_file():
        raise SystemExit(f"set {name} or save the token in {TOKEN_FILES[name]}")
    return path.read_text(encoding="utf-8").strip()


def package_dir(cfg: Config) -> Path:
    pub = cfg["public"]
    return cfg.path_of("release") / f"{pub['name']}-{pub['version']}"


def zip_path(cfg: Config) -> Path:
    return package_dir(cfg).parent / f"{package_dir(cfg).name}.zip"


def make_zip(cfg: Config) -> Path:
    src, out = package_dir(cfg), zip_path(cfg)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(p for p in src.rglob("*") if p.is_file()):
            info = zipfile.ZipInfo(f"{src.name}/{path.relative_to(src).as_posix()}", date_time=ZIP_DATE)
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    print(f"data zip: {out}")
    return out


def zenodo_metadata(pub: dict) -> dict:
    description = (f"<p>{pub['description']}</p><p>Files: <code>{pub['name']}-{pub['version']}.zip</code> holds "
                   "the data (Parquet tables, schemas, dataset card, checksums; CC BY 4.0). "
                   f"<code>{pub['name']}-code-{pub['version']}.tar.gz</code> is the code that builds it (MIT). "
                   "The answers bundle holds the saved model answers that let the code rebuild the data "
                   "without model calls.</p>")
    meta = {"upload_type": "dataset", "title": pub["title"], "version": pub["version"],
            "publication_date": pub["release_date"], "description": description,
            "creators": [{"name": creator} for creator in pub["creators"]], "access_right": "open",
            "license": pub["licence"].lower(), "keywords": pub["keywords"]}
    urls = link_urls(pub)
    related = [{"identifier": urls["code"], "relation": "isSupplementedBy", "resource_type": "software"}
               if "code" in urls else None,
               {"identifier": urls["huggingface"], "relation": "isIdenticalTo", "resource_type": "dataset"}
               if "huggingface" in urls else None]
    if any(related):
        meta["related_identifiers"] = [r for r in related if r]
    return meta


def _zenodo_session(sandbox: bool):
    import requests

    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {token('ZENODO_TOKEN')}"
    return session, ZENODO[sandbox]


def zenodo_draft(cfg: Config, sandbox: bool) -> None:
    state = cfg.path_of("release") / "zenodo-draft.json"
    if state.exists():
        raise SystemExit(f"{state} exists: a draft was already created ({json.loads(state.read_text())['html']})")
    session, api = _zenodo_session(sandbox)
    meta = dict(zenodo_metadata(cfg["public"]), prereserve_doi=True)
    response = session.post(f"{api}/deposit/depositions", json={"metadata": meta}, timeout=60)
    response.raise_for_status()
    draft = response.json()
    record = {"id": draft["id"], "sandbox": sandbox, "html": draft["links"]["html"],
              "bucket": draft["links"]["bucket"], "doi": draft["metadata"]["prereserve_doi"]["doi"]}
    state.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    print(f"next: set public.links.doi to {record['doi']}, rebuild the package and the zip, then zenodo-upload")


def zenodo_upload(cfg: Config) -> None:
    pub = cfg["public"]
    record = json.loads((cfg.path_of("release") / "zenodo-draft.json").read_text())
    card = (package_dir(cfg) / "README.md").read_text(encoding="utf-8")
    if pub["links"].get("doi") != record["doi"] or record["doi"] not in card:
        raise SystemExit(f"the package must carry the draft's DOI {record['doi']}: set public.links.doi and rebuild")
    files = [zip_path(cfg), cfg.path_of("release") / f"{pub['name']}-code-{pub['version']}.tar.gz",
             *(cfg.root / extra for extra in pub["zenodo_extras"])]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise SystemExit("missing files (run zip and scripts/public_snapshot.py first): " + ", ".join(missing))
    with zipfile.ZipFile(files[0]) as archive:
        if record["doi"] not in archive.read(f"{package_dir(cfg).name}/README.md").decode():
            raise SystemExit("the data zip predates the DOI: run zip again")
    session, api = _zenodo_session(record["sandbox"])
    meta = dict(zenodo_metadata(pub), prereserve_doi=True)
    session.put(f"{api}/deposit/depositions/{record['id']}", json={"metadata": meta}, timeout=60).raise_for_status()
    # Replace files of the same name left by an earlier upload to this draft.
    names = {path.name for path in files}
    stored = session.get(f"{api}/deposit/depositions/{record['id']}/files", timeout=60)
    stored.raise_for_status()
    for item in stored.json():
        if item["filename"] in names:
            session.delete(f"{api}/deposit/depositions/{record['id']}/files/{item['id']}",
                           timeout=60).raise_for_status()
            print(f"replacing {item['filename']}")
    for path in files:
        with path.open("rb") as stream:
            session.put(f"{record['bucket']}/{path.name}", data=stream, timeout=3600).raise_for_status()
        print(f"uploaded {path.name}")
    print(f"draft ready for review: {record['html']}")


def github(cfg: Config, owner: str, snapshot: Path) -> None:
    repo = f"{owner}/{cfg['public']['code']['repository']}"
    exists = subprocess.run(["gh", "repo", "view", repo], capture_output=True).returncode == 0
    if exists:
        subprocess.run(["git", "push", f"https://github.com/{repo}.git", "main:main"], cwd=snapshot, check=True)
        print(f"pushed the new release commit to https://github.com/{repo}")
        return
    subprocess.run(["gh", "repo", "create", repo, "--private", "--source", str(snapshot), "--remote", "origin",
                    "--push", "--description", cfg["public"]["title"]], check=True)
    print(f"private repository https://github.com/{repo}; publish with: gh repo edit {repo} --visibility public "
          "--accept-visibility-change-consequences")


def huggingface(cfg: Config, owner: str) -> None:
    from huggingface_hub import HfApi

    pub = cfg["public"]
    repo = f"{owner}/{pub['name']}"
    if pub["links"].get("huggingface") != repo:
        raise SystemExit(f"set public.links.huggingface to {repo} and rebuild the package first")
    api = HfApi(token=token("HF_TOKEN"))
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
    draft = sub.add_parser("zenodo-draft")
    draft.add_argument("--sandbox", action="store_true")
    sub.add_parser("zenodo-upload")
    hf = sub.add_parser("huggingface")
    hf.add_argument("--owner", required=True)
    args = ap.parse_args()
    cfg = Config.load(args.config)
    if args.target == "zip":
        make_zip(cfg)
    elif args.target == "github":
        github(cfg, args.owner, args.snapshot or cfg.path_of("release") / "code" / cfg["public"]["code"]["repository"])
    elif args.target == "zenodo-draft":
        zenodo_draft(cfg, args.sandbox)
    elif args.target == "zenodo-upload":
        zenodo_upload(cfg)
    else:
        huggingface(cfg, args.owner)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
