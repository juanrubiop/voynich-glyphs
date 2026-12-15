"""Repository hygiene guard.

Blocks commits that would publish private working files, data, transcriptions,
personal information or credentials. Rules live in ``[tool.voynich-hygiene]``
in ``pyproject.toml``. Secret detection proper is delegated to detect-secrets
(see ``.pre-commit-config.yaml``); this script covers the project-specific rules.

Usage:
    python scripts/check_hygiene.py FILE...           # staged files (pre-commit)
    python scripts/check_hygiene.py --message FILE    # commit message (commit-msg)
    python scripts/check_hygiene.py --author          # commit author e-mail
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import socket
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+\.)+[A-Za-z]{2,}\b")
HOME_RE = re.compile(r"(?:/home/|/Users/|[A-Za-z]:\\+Users\\+)([A-Za-z0-9._-]+)")
IVTFF_LOCUS_RE = re.compile(r"^<f\d+[rv]\d*\.[^>]*>")


@dataclass(frozen=True)
class Config:
    forbidden_paths: list[str]
    allowed_paths: list[str]
    forbidden_extensions: list[str]
    allowed_email_domains: list[str]
    allowed_emails: list[str]
    allowed_home_users: list[str]
    allowed_author_email_suffixes: list[str]
    allow_marker: str

    @classmethod
    def load(cls, pyproject: Path = REPO_ROOT / "pyproject.toml") -> Config:
        with pyproject.open("rb") as fh:
            section = tomllib.load(fh)["tool"]["voynich-hygiene"]
        return cls(**{k.replace("-", "_"): v for k, v in section.items()})


def _git_config(key: str) -> str:
    result = subprocess.run(
        ["git", "config", "--get", key], capture_output=True, text=True, check=False
    )
    return result.stdout.strip()


def local_identity_tokens() -> list[str]:
    """Identifiers of this machine and user that must not leak into files.

    Read at run time so they never need to be written into the repository.
    """
    tokens = [_git_config("user.email"), socket.gethostname()]
    return [t for t in tokens if t and "noreply" not in t and len(t) >= 4]


def _mask(value: str) -> str:
    return value[:2] + "***" if len(value) > 2 else "***"


def check_path(rel: str, cfg: Config) -> list[str]:
    errors = []
    if any(fnmatch.fnmatch(rel, p) for p in cfg.forbidden_paths) and not any(
        fnmatch.fnmatch(rel, p) for p in cfg.allowed_paths
    ):
        errors.append(f"{rel}: path is private or generated and must not be committed")
    if Path(rel).suffix.lower() in cfg.forbidden_extensions:
        errors.append(f"{rel}: file type '{Path(rel).suffix}' is not allowed in the repository")
    return errors


def check_text(label: str, text: str, cfg: Config, identity: list[str]) -> list[str]:
    errors = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if cfg.allow_marker in line:
            continue
        where = f"{label}:{lineno}"
        for m in EMAIL_RE.finditer(line):
            email = m.group(0).lower()
            domain = email.rsplit("@", 1)[1]
            if email in cfg.allowed_emails or any(
                domain == d or domain.endswith("." + d) for d in cfg.allowed_email_domains
            ):
                continue
            errors.append(f"{where}: e-mail address {_mask(email)} (personal information)")
        for m in HOME_RE.finditer(line):
            if m.group(1) not in cfg.allowed_home_users:
                errors.append(f"{where}: absolute home-directory path (personal information)")
        lowered = line.lower()
        for token in identity:
            if re.search(rf"(?<![\w.-]){re.escape(token.lower())}(?![\w-])", lowered):
                errors.append(f"{where}: local identity {_mask(token)} (machine or user name)")
        if IVTFF_LOCUS_RE.match(line):
            errors.append(f"{where}: IVTFF transcription line (transcriptions are fetched, never committed)")
    return errors


def read_text(path: Path) -> str | None:
    data = path.read_bytes()
    if b"\x00" in data:
        return None
    return data.decode("utf-8", errors="replace")


def check_files(paths: list[str], cfg: Config) -> list[str]:
    identity = local_identity_tokens()
    errors = []
    for name in paths:
        path = Path(name)
        try:
            rel = path.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            rel = path.as_posix()
        errors += check_path(rel, cfg)
        if path.is_file():
            text = read_text(path)
            if text is not None:
                errors += check_text(rel, text, cfg, identity)
    return errors


def check_message(path: Path, cfg: Config) -> list[str]:
    text = "\n".join(
        line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")
    )
    return check_text("commit message", text, cfg, local_identity_tokens())


def check_author(cfg: Config) -> list[str]:
    email = _git_config("user.email")
    if any(email.endswith(s) for s in cfg.allowed_author_email_suffixes):
        return []
    return [
        "commit author e-mail is not a no-reply address; set one for this repository with\n"
        "  git config user.email <id>+<login>@users.noreply.github.com"
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*")
    parser.add_argument("--message", action="store_true", help="files are commit messages")
    parser.add_argument("--author", action="store_true", help="check the commit author e-mail")
    args = parser.parse_args(argv)

    cfg = Config.load()
    if args.author:
        errors = check_author(cfg)
    elif args.message:
        errors = [e for f in args.files for e in check_message(Path(f), cfg)]
    else:
        errors = check_files(args.files, cfg)

    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
