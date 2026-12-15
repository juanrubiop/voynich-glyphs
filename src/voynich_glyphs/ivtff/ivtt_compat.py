"""Render a parsed IVTFF file the way IVTT would for a subset of its options.

Used by the tests to check the parser against IVTT output on the same files; not part of the pipeline.
Supported: -c0..3, -f0/1, -p0..3, -u0..2, -l0/1, -a0/2, -s0..2, -h0..2, -w1, -b1, +X/-X page selection,
+@T/-@T locus-type selection, -q0..2. Output is always unwrapped (-w1) with blanks removed (-b1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from voynich_glyphs.ivtff.parser import IvtffFile, Locus, RenderOptions

INVALID_LOCATOR = "!"
SLASH_RE = re.compile(r"/(?=\S)")


@dataclass
class IvttOptions:
    foliation: bool = True        # -f0 / -f1
    comments: bool = True         # -c: textual comments (hash lines and <!...>)
    pagevars: bool = True         # -c: page variables and text tags
    render: RenderOptions = field(default_factory=RenderOptions)
    include: dict[str, str] = field(default_factory=dict)   # +Xv
    exclude: dict[str, str] = field(default_factory=dict)   # -Xv
    ltype_in: str | None = None   # +@P or +@Pt
    ltype_ex: str | None = None   # -@P or -@Pt
    q: int = 0                    # -q

    @classmethod
    def from_args(cls, args: list[str]) -> "IvttOptions":
        o = cls()
        r = {}
        for a in args:
            sign, key, val = a[0], a[1], a[2:]
            if key == "x":
                expand = {"0": ["-c1", "-p2"], "1": ["-c3", "-f1", "-p2"], "2": ["-c3", "-f1", "-p2", "-u1"],
                          "3": ["-s1", "-h1"], "4": ["-s1", "-h2"], "5": ["-l1", "-a2"]}[val]
                sub = cls.from_args(expand)
                o = _merge(o, sub, expand)
                r.update(_render_overrides(expand))
                continue
            if key == "@":
                if sign == "+":
                    o.ltype_in = val
                else:
                    o.ltype_ex = val
                continue
            if key.isupper():
                (o.include if sign == "+" else o.exclude)[key] = val
                continue
            if key == "c":
                o.comments = val in ("0", "2")
                o.pagevars = val in ("0", "1", "4")
            elif key == "f":
                o.foliation = val == "0"
            elif key == "q":
                o.q = int(val)
            r.update(_render_overrides([a]))
        o.render = replace(o.render, **r)
        o.render = replace(o.render, comments=o.comments, tags=o.pagevars)
        if o.q:
            o.render = replace(o.render, para=False)
        return o


def _render_overrides(args: list[str]) -> dict:
    r: dict = {}
    for a in args:
        key, val = a[1], a[2:]
        if key == "p":
            r["para"] = val in ("0", "1")
            r["intrusion"] = {"0": "keep", "1": "space", "2": "space", "3": "drop"}[val]
        elif key == "u":
            r["alt"] = {"0": "keep", "1": "first", "2": "unreadable"}[val]
        elif key == "l":
            r["lig"] = {"0": "keep", "1": "strip"}[val]
        elif key == "a":
            r["high"] = {"0": "code", "2": "byte"}[val]
        elif key == "s":
            r["space"] = {"0": ".", "1": " ", "2": ""}[val]
            if val == "2":
                r["uncertain"] = "drop"
                r["intrusion"] = "drop"
        elif key == "h":
            r["uncertain"] = {"0": "keep", "1": "space", "2": "drop"}[val]
    return r


def _merge(o: IvttOptions, sub: IvttOptions, args: list[str]) -> IvttOptions:
    for a in args:
        if a[1] == "c":
            o.comments, o.pagevars = sub.comments, sub.pagevars
        if a[1] == "f":
            o.foliation = sub.foliation
    return o


def _selected_page(page_vars: dict[str, str], o: IvttOptions) -> bool:
    for k, v in o.include.items():
        if page_vars.get(k) != "@" and page_vars.get(k, " ") != v:
            return False
    for k, v in o.exclude.items():
        if page_vars.get(k) != "@" and page_vars.get(k, " ") == v:
            return False
    return True


def _selected_locus(loc: Locus, o: IvttOptions) -> bool:
    eff = loc.variables
    for k, v in o.include.items():
        if eff.get(k, " ") != v:
            return False
    for k, v in o.exclude.items():
        if eff.get(k, " ") == v:
            return False
    if o.ltype_in is not None:
        if loc.ltype[0] != o.ltype_in[0] or (len(o.ltype_in) > 1 and loc.ltype[1] != o.ltype_in[1]):
            return False
    if o.ltype_ex is not None:
        if loc.ltype[0] == o.ltype_ex[0] and (len(o.ltype_ex) == 1 or loc.ltype[1] == o.ltype_ex[1]):
            return False
    if o.q and loc.generic_type == "P":
        if o.q == 1 and not loc.para_start:
            return False
        if o.q == 2 and loc.para_start:
            return False
    return loc.locator != INVALID_LOCATOR


def render_file(f: IvtffFile, o: IvttOptions) -> str:
    """IVTT v2.4 writes the header of every page selected by page variables, even when locus selection
    leaves it without loci (its manual says otherwise; the tool is the reference)."""
    out: list[tuple[int, str]] = []
    if o.foliation:
        out.append((1, f.header))
    if o.comments and not (o.ltype_in or o.ltype_ex):
        out.extend((n, line) for n, line in f.comment_lines if line.strip())
    for page in f.pages:
        if not _selected_page(page.variables, o):
            continue
        if o.foliation:
            head = f"<{page.name}>"
            if o.pagevars:
                head += page.header_line[len(head):].strip()
            out.append((page.line_no, head))
        for loc in page.loci:
            if not _selected_locus(loc, o):
                continue
            text = loc.render(o.render)
            if o.foliation:
                tid = f";{loc.transcriber}" if loc.transcriber else ""
                out.append((loc.line_no, f"<{loc.page}.{loc.num},{loc.locator}{loc.ltype}{tid}>{text}"))
            elif text:
                out.append((loc.line_no, text))
    out.sort(key=lambda t: t[0])
    return "".join((line if line.startswith("#") else _unwrap_quirk(line)) + "\n" for _, line in out)


def _unwrap_quirk(line: str) -> str:
    """When unwrapping (-w1), IVTT drops any '/' that is followed by a non-blank character, also inside
    in-line comments where the format says '/' has no special meaning (e.g. ZL ``<!3/low>``). The parser
    keeps such text as written; this reproduces the tool for comparison only."""
    if line.startswith("<"):
        cut = line.index(">") + 1  # the locator of the locus ID may itself be '/'
        return line[:cut] + SLASH_RE.sub("", line[cut:])
    return SLASH_RE.sub("", line)

