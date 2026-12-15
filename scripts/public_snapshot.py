"""Fresh, history-free copy of the code for the public repository, plus a tarball of it.

    python scripts/public_snapshot.py --config configs/public.yaml [--commit HEAD] [--dest DIR] [--onto URL]

Exports the tracked tree of COMMIT (git archive), drops public.code.exclude, and commits it as the only commit
of a new repository in DIR/code/<repository> (DIR defaults to paths.release), authored with this repository's
no-reply identity and dated with COMMIT's date, so the same commit always gives the same snapshot. Writes
DIR/<name>-code-<version>.tar.gz from that commit. With --onto, the snapshot is instead a new commit on top of
the main branch of the public repository at URL, so the public history holds one commit per release.
"""

from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from voynich_glyphs.config import Config  # noqa: E402

NOREPLY = ("@users.noreply.github.com", "noreply@github.com")  # hygiene: allow (no-reply suffixes)


def git(*args: str, cwd: Path, env: dict | None = None, text: bool = True):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=text,
                          env={**os.environ, **(env or {})}).stdout


def snapshot(cfg: Config, commit: str, out: Path, onto: str | None = None,
             message: str | None = None) -> tuple[Path, Path]:
    pub, code = cfg["public"], cfg["public"]["code"]
    root = cfg.root
    sha = git("rev-parse", "--verify", f"{commit}^{{commit}}", cwd=root).strip()
    name, email = (git("config", key, cwd=root).strip() for key in ("user.name", "user.email"))
    if not email.endswith(NOREPLY):
        raise SystemExit(f"author e-mail {email!r} is not a GitHub no-reply address")
    date = git("show", "-s", "--format=%cI", sha, cwd=root).strip()

    dest = out / "code" / code["repository"]
    if dest.exists():
        shutil.rmtree(dest)
    if onto:
        git("clone", "--quiet", "--branch", "main", onto, str(dest), cwd=out)
        for entry in dest.iterdir():
            if entry.name != ".git":
                shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
    else:
        dest.mkdir(parents=True)
        git("init", "--quiet", "--initial-branch=main", cwd=dest)
    tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", sha, cwd=root, text=False))).extractall(
        dest, filter="data")
    for rel in code["exclude"]:
        target = dest / rel
        if not target.exists():
            raise SystemExit(f"excluded path {rel} is not in {sha[:12]}")
        shutil.rmtree(target) if target.is_dir() else target.unlink()
        for parent in target.parents:
            if parent == dest or any(parent.iterdir()):
                break
            parent.rmdir()

    identity = {"GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": email, "GIT_AUTHOR_DATE": date,
                "GIT_COMMITTER_NAME": name, "GIT_COMMITTER_EMAIL": email, "GIT_COMMITTER_DATE": date}
    git("add", "--all", cwd=dest)
    if onto and not git("status", "--porcelain", cwd=dest).strip():
        raise SystemExit(f"{sha[:12]} has the same tree as the public main branch: nothing to release")
    git("commit", "--quiet", "--no-verify", "--message", message or code["message"], cwd=dest, env=identity)

    prefix = f"{pub['name']}-{pub['version']}"
    tarball = out / f"{pub['name']}-code-{pub['version']}.tar.gz"
    git("archive", "--format=tar.gz", f"--prefix={prefix}/", f"--output={tarball}", "HEAD", cwd=dest)
    print(f"snapshot of {sha[:12]} ({date}): {dest}\ncode archive: {tarball}")
    return dest, tarball


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--dest", type=Path, help="output directory (default: paths.release)")
    ap.add_argument("--onto", help="public repository URL whose main branch the release commit extends")
    ap.add_argument("--message", help="commit message (default: public.code.message)")
    args = ap.parse_args()
    cfg = Config.load(args.config)
    snapshot(cfg, args.commit, args.dest or cfg.path_of("release"), args.onto, args.message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
