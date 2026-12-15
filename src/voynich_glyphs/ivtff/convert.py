"""Alphabet conversion chains built from bitrans rule files (read from the pinned archive)."""

from __future__ import annotations

import hashlib
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

from voynich_glyphs.ivtff.bitrans import Rules, translate, translate_fragment


class ChainError(ValueError):
    pass


@dataclass
class Step:
    rules_file: str
    direction: int
    rules: Rules
    sha256: str

    @property
    def alpha_in(self) -> str:
        return self.rules.alpha_in

    @property
    def alpha_out(self) -> str:
        return self.rules.alpha_out


class RuleArchive:
    def __init__(self, path: Path):
        self.path = path
        self._zip = zipfile.ZipFile(path)

    def text(self, name: str) -> str:
        return self._zip.read(name).decode("latin-1")

    def sha256(self, name: str) -> str:
        return hashlib.sha256(self._zip.read(name)).hexdigest()

    def step(self, name: str, direction: int) -> Step:
        return Step(name, direction, Rules.parse(self.text(name), direction), self.sha256(name))


@dataclass
class Chain:
    source_alphabet: str
    target_alphabet: str
    steps: list[Step]

    @classmethod
    def build(cls, archive: RuleArchive, spec: list, source: str, target: str) -> "Chain":
        steps = [archive.step(name, int(d)) for name, d in spec]
        cur = source
        for s in steps:
            if s.alpha_in != cur:
                raise ChainError(f"{s.rules_file} (direction {s.direction}) expects {s.alpha_in!r}, chain is at {cur!r}")
            cur = s.alpha_out
        if cur != target:
            raise ChainError(f"chain from {source!r} ends at {cur!r}, expected {target!r}")
        return cls(source, target, steps)

    def file_text(self, text: str) -> str:
        for s in self.steps:
            text = translate(text, s.rules)
        return text

    def fragment(self, text: str) -> tuple[str, str]:
        """Convert one word (or any fragment); returns output and the residue of the last step."""
        residue = ""
        for s in self.steps:
            text, residue = translate_fragment(text, s.rules)
        return text, residue


def residue_without_markup(residue: str, markup: str) -> str:
    return "".join(c for c in residue if c not in markup)


def split_sta(text: str, glyph_re: str, unreadable: str) -> tuple[list[str], str]:
    """Split STA text (first alternatives, no brackets) into codes; returns codes and leftover characters."""
    pat = re.compile(f"{glyph_re}|{re.escape(unreadable)}")
    codes, left, i = [], [], 0
    while i < len(text):
        m = pat.match(text, i)
        if m:
            codes.append(m.group(0))
            i = m.end()
        else:
            left.append(text[i])
            i += 1
    return codes, "".join(left)
