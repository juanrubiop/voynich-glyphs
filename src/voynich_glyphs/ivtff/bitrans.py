"""Reimplementation of R. Zandbergen's bitrans (v1.5) substitution engine.

Faithful to the C tool's behaviour, including its quirks, so that output can be compared byte for byte with
the compiled reference (see tests). Text is handled as bytes decoded as latin-1, so one character is one byte,
as in the C code.

Behaviour reproduced from bitrans.c:
- rules file: ``##BIT`` header with direction flag (column 6) and alphabet codes (columns 8-11, 13-16);
  optional ``#=x`` separator redefinition on line 2; up to 6 comment definitions ``a(comment)b``; ``------``
  sort blockers; substitution records of 2-8 blank-separated fields; ``&XXXX;`` Unicode references.
- rules are sorted by a bubble sort on effective length (separator = 1, other characters = 2), longest first,
  with blockers indexed by sorted position as in the C code.
- each line is padded with one space on both sides; separators (space, period, comma) outside comments are
  replaced by the separator placeholder; rules are applied in sorted order, left to right, never touching
  text already produced by an earlier substitution or inside a comment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

HEADER = "##BIT"
COMMENT_TAG = "(comment)"
BLOCKER = "------"
SEPARATORS = (" ", ".", ",")
MAX_FIELDS = 8
IVTFF_HEADERS = ("#=IVTFF", "#=VDBTF")
ALPHA_FIELD = slice(8, 12)  # alphabet code in an IVTFF/VDBTF header line
# Linear congruential generator constants of bitrans.c ``localrand`` (used only for homophonic rules).
LCG_MUL, LCG_ADD, LCG_DIV, LCG_MOD = 1103515245, 12345, 65536, 2048


class BitransError(ValueError):
    pass


def _unicode_token(tok: str) -> tuple[str, int]:
    """Expand ``&XXXX;`` references into UTF-8 bytes (as latin-1 characters)."""
    out, i = [], 0
    while i < len(tok):
        ch = tok[i]
        if ch == "&" and len(tok) - i > 5 and tok[i + 5] == ";":
            hexs = tok[i + 1:i + 5]
            if not all(c in "0123456789ABCDEF" for c in hexs):
                raise BitransError(f"illegal unicode in rules token {tok!r}")
            out.append(chr(int(hexs, 16)).encode("utf-8").decode("latin-1"))
            i += 6
            continue
        out.append(ch)
        i += 1
    return "".join(out), 0


def _sort_length(tok: str, sep: str) -> int:
    # utproc: +1 for each separator character, +2 for anything else; a &XXXX; reference counts once (2).
    n, i = 0, 0
    while i < len(tok):
        if tok[i] == "&" and len(tok) - i > 5 and tok[i + 5] == ";":
            n += 2
            i += 6
            continue
        n += 1 if tok[i] == sep else 2
        i += 1
    return n


@dataclass
class Rule:
    source: str          # input token, Unicode expanded
    targets: list[str]   # output token(s)
    sort_len: int
    blocked: bool = False  # a ------ record followed this rule (C: sblk[ndef-1])


@dataclass
class Rules:
    direction: int
    bidirectional: bool
    alpha_in: str
    alpha_out: str
    sep: str = "#"
    line_comments: list[str] = field(default_factory=list)
    span_comments: list[tuple[str, str]] = field(default_factory=list)
    rules: list[Rule] = field(default_factory=list)
    order: list[int] = field(default_factory=list)
    homophonic: bool = False

    @classmethod
    def load(cls, path: str | Path, direction: int = 1) -> "Rules":
        text = Path(path).read_bytes().decode("latin-1")
        return cls.parse(text, direction)

    @classmethod
    def parse(cls, text: str, direction: int = 1) -> "Rules":
        if direction not in (1, 2):
            raise BitransError("direction must be 1 or 2")
        lines = text.replace("\r", "").split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        if not lines or not lines[0].startswith(HEADER):
            raise BitransError("rules file has no valid header")
        head = lines[0]
        cdir = head[5] if len(head) > 5 else " "
        if cdir == "1" and direction == 2 or cdir == "2" and direction == 1:
            raise BitransError(f"user-requested direction {direction} forbidden")
        a, b = ("    ", "    ")
        if len(head) >= 16:
            a, b = head[7:11], head[12:16]
        if direction == 2:
            a, b = b, a
        r = cls(direction=direction, bidirectional=cdir == " ", alpha_in=a, alpha_out=b)

        for nlin, line in enumerate(lines[1:], start=2):
            words = line.split(" ")
            words = [w for w in words if w]
            if len(words) > MAX_FIELDS:  # C keeps overwriting the 8th field
                words = words[:MAX_FIELDS - 1] + [words[-1]]
            if not words:
                continue
            if len(words) == 1:
                if line.startswith("#="):
                    if nlin != 2:
                        raise BitransError("invalid line for #= record")
                    r.sep = line[2]
                    if r.sep == "&":
                        raise BitransError("separator & not allowed")
                    continue
                i0 = line.find(COMMENT_TAG)
                if i0 >= 0:
                    opener = line[i0 - 1]
                    closer = line[i0 + len(COMMENT_TAG)] if len(line) - i0 > len(COMMENT_TAG) else " "
                    if closer == " ":
                        r.line_comments.append(opener)
                    else:
                        r.span_comments.append((opener, closer))
                    continue
                if line == BLOCKER:
                    if r.rules:
                        r.rules[-1].blocked = True
                    continue
                raise BitransError(f"single-word record not recognised: {line!r}")
            if len(words) > 2:
                r.homophonic = True
            if direction == 1:
                src = _unicode_token(words[0])[0]
                tgts = [_unicode_token(w)[0] for w in words[1:]]
                r.rules.append(Rule(src, tgts, _sort_length(words[0], r.sep)))
            else:
                tgt = _unicode_token(words[0])[0]
                for w in words[1:]:
                    r.rules.append(Rule(_unicode_token(w)[0], [tgt], _sort_length(w, r.sep)))
        r._check_and_sort()
        return r

    def _check_and_sort(self) -> None:
        seen: dict[str, int] = {}
        dups = []
        for rule in self.rules:
            if rule.source in seen:
                dups.append(rule.source)
            seen[rule.source] = 1
        if dups:
            raise BitransError(f"multiple rules for {sorted(set(dups))}")
        ix = list(range(len(self.rules)))
        blocked = [rule.blocked for rule in self.rules]  # indexed by position, as sblk[] in the C code
        jjend = len(ix) - 1
        didswap = True
        while didswap and jjend >= 0 and len(ix) > 1:
            didswap = False
            for js in range(jjend):
                i1, i2 = ix[js], ix[js + 1]
                if self.rules[i2].sort_len > self.rules[i1].sort_len and not blocked[js]:
                    ix[js], ix[js + 1] = i2, i1
                    didswap = True
            jjend -= 1
        self.order = ix


class _Rand:
    def __init__(self) -> None:
        self.seed = 1

    def __call__(self, nmax: int) -> int:
        self.seed = ((self.seed * LCG_MUL + LCG_ADD) // LCG_DIV) % LCG_MOD
        return self.seed % (nmax + 1)


def _translate_line(line: str, rules: Rules, ivtff: bool, rand: _Rand,
                    whole_line: bool = True) -> tuple[str, str]:
    """Return the translated line and the characters no rule substituted (outside comments, excluding
    separators), as bitrans's -w check counts them."""
    sep = rules.sep
    text = list(" " + line + " ")
    n = len(text)
    if whole_line and any(text[1] == c for c in rules.line_comments):
        return line, ""
    modt = [" "] * n
    closer = None
    for j in range(n):
        if closer is None:
            for op, cl in rules.span_comments:
                if text[j] == op:
                    closer = cl
                    modt[j] = "-"
        else:
            modt[j] = "-"
            if text[j] == closer:
                closer = None
    spcs = [" "] * n
    ch = None
    for j in range(n):
        if modt[j] == " ":
            ch = text[j]
            if ch in SEPARATORS:
                spcs[j] = ch
                text[j] = sep
            else:
                spcs[j] = "+"
        if ch == sep:  # C reads the last character seen outside a comment here
            spcs[j] = sep
            modt[j] = "-"

    default_sep = "." if ivtff else " "
    for jr in rules.order:
        rule = rules.rules[jr]
        src = rule.source
        leni = len(src)
        newloc = 0
        while True:
            s = "".join(text)
            loc = s.find(src, newloc) if newloc >= 0 else -1
            if loc < 0:
                break
            tgt = rule.targets[0] if len(rule.targets) == 1 else rule.targets[rand(len(rule.targets) - 1)]
            leno = len(tgt)
            sepkeep = default_sep
            free = True
            for k in range(leni):
                if modt[loc + k] != " ":
                    free = False
                if text[loc + k] == sep:
                    sepkeep = spcs[loc + k]
            if not free:
                newloc = loc + leni
                continue
            newloc = loc + leno
            if leno > leni:
                d = leno - leni
                text[loc:loc] = [" "] * d
                modt[loc:loc] = [" "] * d
                spcs[loc:loc] = [" "] * d
            elif leno < leni:
                d = leni - leno
                del text[loc:loc + d]
                del modt[loc:loc + d]
                del spcs[loc:loc + d]
            for k, c in enumerate(tgt):
                text[loc + k] = c
                if c == sep:
                    spcs[loc + k] = sepkeep
                else:
                    spcs[loc + k] = " "
                    modt[loc + k] = "-"
    out, unsub = [], []
    for j in range(1, len(text) - 1):
        c = text[j]
        if modt[j] == " ":
            if c == sep:
                c = spcs[j]
            else:
                unsub.append(c)
        out.append(c)
    return "".join(out), "".join(unsub)


def translate(text: str, rules: Rules) -> str:
    """Translate a whole file's text (latin-1 decoded bytes, newline-terminated lines) as bitrans would."""
    if text and not text.endswith("\n"):
        raise BitransError("incomplete record before EOF")
    lines = text.replace("\r", "").split("\n")[:-1]
    if not lines:
        return ""
    first = lines[0]
    ivtff = any(first.startswith(h) for h in IVTFF_HEADERS)
    if ivtff and first[ALPHA_FIELD] == rules.alpha_in:
        first = first[:ALPHA_FIELD.start] + rules.alpha_out + first[ALPHA_FIELD.stop:]
        lines[0] = first
    rand = _Rand()
    return "".join(_translate_line(line, rules, ivtff, rand)[0] + "\n" for line in lines)


def translate_fragment(fragment: str, rules: Rules, ivtff: bool = True) -> tuple[str, str]:
    """Translate one piece of transliterated text (for example a single word) as if it were a line of an
    IVTFF file. Returns the output and the characters left unsubstituted. Homophonic rules use a fresh
    generator, so only deterministic rule files give results identical to whole-file translation.
    Full-line comment markers are not checked: a fragment is never a whole line (v101 uses '#' as a
    character, so a word may start with it)."""
    return _translate_line(fragment, rules, ivtff, _Rand(), whole_line=False)


def translate_file(src: str | Path, rules: Rules) -> str:
    return translate(Path(src).read_bytes().decode("latin-1"), rules)
