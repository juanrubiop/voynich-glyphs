"""IVTFF 2.0 parser (format document issue 2.0.2, R. Zandbergen).

Parses a transliteration file into pages and loci, and each locus's transliterated text into tokens:

- word content: ``Plain`` (one alphabet character), ``High`` (``@nnn;``), ``Lig`` (``{...}``), ``Alt``
  (``[a:b]``, first option most likely);
- separators: ``Sep`` with kind ``space`` (``.``), ``uncertain`` (``,``), ``drawing`` (``<->``) or
  ``drawing_misaligned`` (``<~>``);
- annotations: ``Comment`` (``<!...>``), ``Tag`` (``<@X=y>``), ``Mark`` (``<%>`` paragraph start, ``<$>`` end).

``?`` (unreadable character) is kept as a ``Plain``; ``???`` is three of them, as in the files.
Rendering options mirror IVTT's processing options so the parser can be checked against IVTT output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Union

FILE_MAGIC = "#=IVTFF"
LOCUS_RE = re.compile(
    r"^<(?P<page>[^.,;<>\s]+)\.(?P<num>\d{1,3}),(?P<locator>[@+*=&~/!])(?P<ltype>[A-Z][a-z0-9])"
    r"(?:;(?P<transcriber>.))?>"
)
PAGE_RE = re.compile(r"^<(?P<page>[^.,;<>\s]+)>")
PAGE_VAR_RE = re.compile(r"\$([A-Z])=(\S)")
TAG_RE = re.compile(r"^@([A-Z])=(.)$")
HIGH_RE = re.compile(r"@(\d{3});")
CONT = "/"
UNREADABLE = "?"

SEP_CHARS = {".": "space", ",": "uncertain"}
DEDICATED = {"-": "drawing", "~": "drawing_misaligned", "%": "para_start", "$": "para_end"}
SEP_KINDS = ("space", "uncertain", "drawing", "drawing_misaligned")


class IvtffError(ValueError):
    def __init__(self, msg: str, line_no: int | None = None):
        super().__init__(f"line {line_no}: {msg}" if line_no else msg)
        self.line_no = line_no


# ---------------------------------------------------------------- tokens


@dataclass(frozen=True)
class Plain:
    ch: str


@dataclass(frozen=True)
class High:
    code: int


@dataclass(frozen=True)
class Lig:
    parts: tuple["Glyph", ...]


@dataclass(frozen=True)
class Alt:
    options: tuple[tuple["Glyph", ...], ...]


@dataclass(frozen=True)
class Sep:
    kind: str


@dataclass(frozen=True)
class Comment:
    text: str


@dataclass(frozen=True)
class Tag:
    var: str
    value: str


@dataclass(frozen=True)
class Mark:
    kind: str  # para_start | para_end


Glyph = Union[Plain, High, Lig]
Content = Union[Plain, High, Lig, Alt]
Token = Union[Plain, High, Lig, Alt, Sep, Comment, Tag, Mark]


def _parse_high(s: str, i: int, line_no: int | None) -> tuple[High, int]:
    m = HIGH_RE.match(s, i)
    if not m:
        raise IvtffError(f"bad high-ascii code at {s[i:i + 5]!r}", line_no)
    code = int(m.group(1))
    if not 128 <= code <= 255:
        raise IvtffError(f"high-ascii code {code} out of range", line_no)
    return High(code), m.end()


def _parse_glyphs(s: str, line_no: int | None, allow_lig: bool) -> tuple[Glyph, ...]:
    out: list[Glyph] = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == "@":
            g, i = _parse_high(s, i, line_no)
            out.append(g)
            continue
        if c == "{" and allow_lig:
            j = s.find("}", i)
            if j < 0:
                raise IvtffError("unclosed ligature", line_no)
            out.append(Lig(_parse_glyphs(s[i + 1:j], line_no, allow_lig=False)))
            i = j + 1
            continue
        if c in "{}[]:<>.,;":
            raise IvtffError(f"special character {c!r} not allowed here: {s!r}", line_no)
        out.append(Plain(c))
        i += 1
    return tuple(out)


def tokenize(text: str, line_no: int | None = None) -> list[Token]:
    """Tokenize the transliterated text of one locus (after unwrapping). Whitespace outside comments is
    dropped (IVTFF: whitespace has no meaning)."""
    toks: list[Token] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in " \t":
            i += 1
            continue
        if c == "<":
            j = text.find(">", i)
            if j < 0:
                raise IvtffError("unclosed in-line comment", line_no)
            body = text[i + 1:j]
            if body.startswith("!"):
                toks.append(Comment(body[1:]))
            elif body.startswith("@"):
                m = TAG_RE.match(body)
                if not m:
                    raise IvtffError(f"bad text tag <{body}>", line_no)
                toks.append(Tag(m.group(1), m.group(2)))
            elif len(body) == 1 and body in DEDICATED:
                kind = DEDICATED[body]
                toks.append(Sep(kind) if kind in SEP_KINDS else Mark(kind))
            else:
                raise IvtffError(f"unknown dedicated comment <{body}>", line_no)
            i = j + 1
            continue
        if c in SEP_CHARS:
            toks.append(Sep(SEP_CHARS[c]))
            i += 1
            continue
        if c == "{":
            j = text.find("}", i)
            if j < 0:
                raise IvtffError("unclosed ligature", line_no)
            toks.append(Lig(_parse_glyphs(text[i + 1:j], line_no, allow_lig=False)))
            i = j + 1
            continue
        if c == "[":
            j = text.find("]", i)
            if j < 0:
                raise IvtffError("unclosed alternative reading", line_no)
            opts = text[i + 1:j].split(":")
            if len(opts) < 2:
                raise IvtffError(f"alternative reading without ':' {text[i:j + 1]!r}", line_no)
            toks.append(Alt(tuple(_parse_glyphs(o, line_no, allow_lig=True) for o in opts)))
            i = j + 1
            continue
        if c == "@":
            g, i = _parse_high(text, i, line_no)
            toks.append(g)
            continue
        if c in "}]>;":
            raise IvtffError(f"unmatched {c!r}", line_no)
        toks.append(Plain(c))
        i += 1
    return toks


# ---------------------------------------------------------------- rendering


@dataclass(frozen=True)
class RenderOptions:
    """Processing choices, named after the IVTT options they correspond to."""

    comments: bool = True        # -c: keep <!...> textual comments
    tags: bool = True            # -c: keep <@X=y> text tags
    para: bool = True            # -p: keep <%> and <$>
    intrusion: str = "keep"      # -p: keep | space (certain space) | drop
    alt: str = "keep"            # -u: keep | first | unreadable (one ?)
    lig: str = "keep"            # -l: keep | strip
    high: str = "code"           # -a: code (@nnn;) | byte (chr(nnn))
    space: str = "."             # -s: output for a certain space ('.', ' ' or '')
    uncertain: str = "keep"      # -h: keep | space (as certain) | drop


def _render_glyphs(gs, o: RenderOptions) -> str:
    out = []
    for g in gs:
        if isinstance(g, Plain):
            out.append(g.ch)
        elif isinstance(g, High):
            out.append(f"@{g.code:03d};" if o.high == "code" else chr(g.code))
        elif isinstance(g, Lig):
            inner = _render_glyphs(g.parts, o)
            out.append(inner if o.lig == "strip" else "{" + inner + "}")
    return "".join(out)


def render(tokens: list[Token], o: RenderOptions = RenderOptions()) -> str:
    out: list[str] = []
    for t in tokens:
        if isinstance(t, (Plain, High, Lig)):
            out.append(_render_glyphs((t,), o))
        elif isinstance(t, Alt):
            if o.alt == "first":
                out.append(_render_glyphs(t.options[0], o))
            elif o.alt == "unreadable":
                out.append(UNREADABLE)
            else:
                out.append("[" + ":".join(_render_glyphs(op, o) for op in t.options) + "]")
        elif isinstance(t, Sep):
            if t.kind == "space":
                out.append(o.space)
            elif t.kind == "uncertain":
                out.append({"keep": ",", "space": o.space, "drop": ""}[o.uncertain])
            else:
                if o.intrusion == "keep":
                    out.append("<->" if t.kind == "drawing" else "<~>")
                elif o.intrusion == "space":
                    out.append(o.space)
        elif isinstance(t, Comment):
            if o.comments:
                out.append(f"<!{t.text}>")
        elif isinstance(t, Tag):
            if o.tags:
                out.append(f"<@{t.var}={t.value}>")
        elif isinstance(t, Mark):
            if o.para:
                out.append("<%>" if t.kind == "para_start" else "<$>")
    return "".join(out)


# ---------------------------------------------------------------- words


@dataclass
class Word:
    """A maximal run of word content between separators (or line ends). Comments inside or touching the
    word are kept as annotations."""

    index: int                    # 0-based position in the locus
    content: tuple[Content, ...]
    sep_before: str               # line_start or a Sep kind
    sep_after: str                # line_end or a Sep kind
    comments: tuple[str, ...] = ()

    def render(self, o: RenderOptions = RenderOptions()) -> str:
        return render(list(self.content), o)

    @property
    def has_alt(self) -> bool:
        return any(isinstance(c, Alt) for c in self.content)

    @property
    def has_unreadable(self) -> bool:
        def walk(gs):
            for g in gs:
                if isinstance(g, Plain) and g.ch == UNREADABLE:
                    return True
                if isinstance(g, Lig) and walk(g.parts):
                    return True
                if isinstance(g, Alt) and any(walk(op) for op in g.options):
                    return True
            return False
        return walk(self.content)

    @property
    def has_lig(self) -> bool:
        def walk(gs):
            return any(isinstance(g, Lig) or (isinstance(g, Alt) and any(walk(op) for op in g.options))
                       for g in gs)
        return walk(self.content)

    @property
    def has_high(self) -> bool:
        def walk(gs):
            for g in gs:
                if isinstance(g, High):
                    return True
                if isinstance(g, Lig) and walk(g.parts):
                    return True
                if isinstance(g, Alt) and any(walk(op) for op in g.options):
                    return True
            return False
        return walk(self.content)


def split_words(tokens: list[Token]) -> list[Word]:
    words: list[Word] = []
    cur: list[Content] = []
    comments: list[str] = []
    before = "line_start"
    for t in tokens:
        if isinstance(t, Sep):
            if cur:
                words.append(Word(len(words), tuple(cur), before, t.kind, tuple(comments)))
                cur, comments = [], []
            elif comments and words:
                words[-1].comments = words[-1].comments + tuple(comments)
                comments = []
            before = t.kind
        elif isinstance(t, (Plain, High, Lig, Alt)):
            cur.append(t)
        elif isinstance(t, Comment):
            comments.append(t.text)
    if cur:
        words.append(Word(len(words), tuple(cur), before, "line_end", tuple(comments)))
    elif comments and words:
        words[-1].comments = words[-1].comments + tuple(comments)
    return words


# ---------------------------------------------------------------- file structure


@dataclass
class Locus:
    page: str
    num: int
    locator: str
    ltype: str
    transcriber: str | None
    text: str                    # transliterated text after unwrapping, as in the file
    line_no: int                 # first physical line (1-based)
    tokens: list[Token]
    variables: dict[str, str]    # effective page variables and text tags for this locus

    @property
    def locus_id(self) -> str:
        return f"{self.page}.{self.num}"

    @property
    def generic_type(self) -> str:
        return self.ltype[0]

    @property
    def para_start(self) -> bool:
        return any(isinstance(t, Mark) and t.kind == "para_start" for t in self.tokens)

    @property
    def para_end(self) -> bool:
        return any(isinstance(t, Mark) and t.kind == "para_end" for t in self.tokens)

    def words(self) -> list[Word]:
        return split_words(self.tokens)

    def render(self, o: RenderOptions = RenderOptions()) -> str:
        return render(self.tokens, o)


@dataclass
class Page:
    name: str
    header_line: str
    line_no: int
    variables: dict[str, str]
    loci: list[Locus] = field(default_factory=list)


@dataclass
class IvtffFile:
    header: str
    alphabet: str
    format_version: str
    origin: str
    pages: list[Page]
    comment_lines: list[tuple[int, str]]
    whitespace_in_text: int = 0  # count of loci whose text had blanks outside comments

    def loci(self) -> Iterator[Locus]:
        for p in self.pages:
            yield from p.loci

    def page(self, name: str) -> Page:
        for p in self.pages:
            if p.name == name:
                return p
        raise KeyError(name)


def _logical_lines(lines: list[str]) -> Iterator[tuple[int, str]]:
    """Join continuation lines (``... /`` followed by ``/ ...``)."""
    i = 0
    while i < len(lines):
        start = i
        line = lines[i]
        if not line.startswith("#"):
            while line.rstrip().endswith(CONT) and i + 1 < len(lines) and lines[i + 1].startswith(CONT):
                i += 1
                line = line.rstrip()[:-1].rstrip() + lines[i][1:].lstrip()
        yield start + 1, line
        i += 1


def _strip_comments(text: str) -> str:
    return re.sub(r"<[^>]*>", "", text)


def parse(text: str) -> IvtffFile:
    lines = text.replace("\r", "").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if not lines or not lines[0].startswith(FILE_MAGIC):
        raise IvtffError("no IVTFF file header", 1)
    header = lines[0]
    hfields = header.split()
    alphabet = header[8:12]
    fmt = hfields[2] if len(hfields) > 2 else ""
    origin = hfields[3] if len(hfields) > 3 else ""

    pages: list[Page] = []
    comments: list[tuple[int, str]] = []
    whitespace = 0
    tags: dict[str, str] = {}
    for line_no, line in _logical_lines(lines[1:]):
        line_no += 1  # account for the header line
        if line.startswith("#") or not line.strip():
            comments.append((line_no, line))
            continue
        if not line.startswith("<"):
            raise IvtffError(f"line does not start with #, < or /: {line[:40]!r}", line_no)
        m = LOCUS_RE.match(line)
        if m is None:
            pm = PAGE_RE.match(line)
            if pm is None:
                raise IvtffError(f"bad locus or page header {line[:30]!r}", line_no)
            pvars = dict(PAGE_VAR_RE.findall(line[pm.end():]))
            pages.append(Page(pm.group("page"), line, line_no, pvars))
            tags = {}
            continue
        if not pages or m.group("page") != pages[-1].name:
            raise IvtffError(f"locus {m.group(0)} does not match the current page", line_no)
        body = line[m.end():]
        stripped = body.lstrip(" \t")
        if " " in _strip_comments(stripped).strip() or "\t" in _strip_comments(stripped):
            whitespace += 1
        toks = tokenize(stripped, line_no)
        for t in toks:
            if isinstance(t, Tag):
                tags[t.var] = t.value
        page = pages[-1]
        eff = {}
        for k, v in page.variables.items():
            if v == "@":
                if k in tags and tags[k] != "@":
                    eff[k] = tags[k]
            else:
                eff[k] = v
        page.loci.append(Locus(
            page=m.group("page"), num=int(m.group("num")), locator=m.group("locator"),
            ltype=m.group("ltype"), transcriber=m.group("transcriber"), text=stripped,
            line_no=line_no, tokens=toks, variables=eff,
        ))
    return IvtffFile(header, alphabet, fmt, origin, pages, comments, whitespace)


def parse_file(path: str | Path) -> IvtffFile:
    return parse(Path(path).read_bytes().decode("latin-1"))
