"""Sequence alignment of word lists with merges and splits (dynamic programming).

Used to link box readings to IT words (L1) and IT words to the other readers' words (L2). Costs come from
the config; nothing here is tuned.
"""

from __future__ import annotations

from dataclasses import dataclass


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def norm_dist(a: str, b: str) -> float:
    """Levenshtein distance divided by the longer length (0 identical, 1 nothing in common)."""
    n = max(len(a), len(b))
    return levenshtein(a, b) / n if n else 0.0


@dataclass(frozen=True)
class AlignCosts:
    gap: float            # cost of leaving one word unmatched
    group_penalty: float  # extra cost per additional word in a merge or split
    max_group: int        # largest number of words joined on one side
    band: int | None = None  # |i - j| limit on the DP lattice (None: unbanded)
    repair_gaps: AlignCosts | None = None  # optional second pass on unaligned L2 reader words

    @classmethod
    def from_cfg(cls, d: dict) -> "AlignCosts":
        repair = d.get("repair_gaps")
        return cls(float(d["gap"]), float(d["group_penalty"]), int(d["max_group"]), d.get("band"),
                   cls.from_cfg(repair) if repair else None)


@dataclass(frozen=True)
class Op:
    a: tuple[int, ...]   # indices into the first list (empty: word of b unmatched)
    b: tuple[int, ...]   # indices into the second list (empty: word of a unmatched)
    cost: float

    @property
    def kind(self) -> str:
        if not self.a or not self.b:
            return "unmatched"
        if len(self.a) == len(self.b) == 1:
            return "1:1"
        return "merge" if len(self.a) > len(self.b) else "split"


def align(a: list[str], b: list[str], costs: AlignCosts) -> list[Op]:
    """Minimum-cost monotone alignment. A group of k words of ``a`` may pair with a group of l words of
    ``b`` when min(k, l) == 1 and max(k, l) <= max_group; the pair costs the normalised edit distance of the
    joined strings plus ``group_penalty`` per extra word. Ties prefer 1:1, then fewer operations."""
    n, m = len(a), len(b)
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back: list[list[tuple[int, int] | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    g = costs.max_group
    steps = [(0, 1), (1, 0)] + [(1, l) for l in range(1, g + 1)] + [(k, 1) for k in range(2, g + 1)]
    for i in range(n + 1):
        for j in range(m + 1):
            if costs.band is not None and abs(i - j) > costs.band:
                continue
            c0 = cost[i][j]
            if c0 == inf:
                continue
            for k, l in steps:
                ii, jj = i + k, j + l
                if ii > n or jj > m:
                    continue
                if k == 0 or l == 0:
                    c = costs.gap
                else:
                    c = norm_dist("".join(a[i:ii]), "".join(b[j:jj])) + costs.group_penalty * (k + l - 2)
                if c0 + c < cost[ii][jj] - 1e-12:
                    cost[ii][jj] = c0 + c
                    back[ii][jj] = (i, j)
    if cost[n][m] == inf:
        raise ValueError("no alignment within the band")
    ops: list[Op] = []
    i, j = n, m
    while (i, j) != (0, 0):
        pi, pj = back[i][j]  # type: ignore[misc]
        ops.append(Op(tuple(range(pi, i)), tuple(range(pj, j)), cost[i][j] - cost[pi][pj]))
        i, j = pi, pj
    ops.reverse()
    return ops
