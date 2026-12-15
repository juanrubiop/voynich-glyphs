"""Tests for the repository hygiene guard.

Sample personal data is assembled at run time so this file itself passes the guard.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "check_hygiene", Path(__file__).resolve().parent.parent / "scripts" / "check_hygiene.py"
)
hygiene = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = hygiene
_SPEC.loader.exec_module(hygiene)

AT = "@"


@pytest.fixture(scope="module")
def cfg():
    return hygiene.Config.load()


@pytest.mark.parametrize(
    "rel",
    [
        "CLAUDE.md",
        "SPEC.md",
        "scratch/notes.md",
        "data/raw/s1/f1r.json",
        "tools/ivtt/ivtt.c",
        "qa/report.html",
        ".env",
        ".claude/settings.local.json",
        "docs/f1r.tif",
        "out/words.parquet",
    ],
)
def test_forbidden_paths(cfg, rel):
    assert hygiene.check_path(rel, cfg)


@pytest.mark.parametrize(
    "rel", ["README.md", "qa/notes/strokes-2026-12-09.md", ".env.example", "src/pkg/mod.py"]
)
def test_allowed_paths(cfg, rel):
    assert not hygiene.check_path(rel, cfg)


@pytest.mark.parametrize(
    "line",
    [
        "contact: jane.doe" + AT + "gmail.com",
        "path = '/ho" + "me/jdoe/Code/voynich'",
        "C:\\Us" + "ers\\jdoe\\data",
        "<f1r.1,@P0>       aaa.bbb.ccc",
    ],
)
def test_content_violations(cfg, line):
    assert hygiene.check_text("x", line, cfg, identity=[])


@pytest.mark.parametrize(
    "line",
    [
        "Co-Authored-By: Claude <noreply" + AT + "anthropic.com>",
        "Co-Authored-By: Codex <noreply" + AT + "openai.com>",
        "123+someone" + AT + "users.noreply.github.com",
        "user" + AT + "example.com",
        "/home/runner/work/repo",
        "locus f1r.3 is the third line",
        "jane.doe" + AT + "gmail.com  # hygiene: allow",
    ],
)
def test_content_allowed(cfg, line):
    assert not hygiene.check_text("x", line, cfg, identity=[])


def test_local_identity_token(cfg):
    assert hygiene.check_text("x", "built on host mybox42 today", cfg, identity=["mybox42"])
    assert not hygiene.check_text("x", "mybox420 is different", cfg, identity=["mybox42"])


def test_messages_do_not_echo_full_values(cfg):
    email = "jane.doe" + AT + "gmail.com"
    (error,) = hygiene.check_text("x", email, cfg, identity=[])
    assert email not in error
