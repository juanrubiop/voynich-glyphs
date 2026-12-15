"""L9 runner: candidates -> tiles -> model verdicts (round 1), pointed writing -> verdicts (round 2)."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config, hash_config
from voynich_glyphs.coverage import candidates as C
from voynich_glyphs.coverage.llm import BudgetExceeded, Judge, PlanLimitReached
from voynich_glyphs.images import load_s1
from voynich_glyphs.ink.run import load_map

log = logging.getLogger(__name__)
CLASSES = ["writing", "drawing", "stain", "unsure"]
CONFIRM_CLASSES = ["writing", "mixed", "drawing", "stain", "unsure"]


def coverage_hash(cc: dict) -> str:
    return hash_config(cc)


def schema_for(cc: dict, with_points: bool, classes: list[str] = CLASSES) -> dict:
    cand = {"type": "object", "additionalProperties": False, "required": ["id", "class"],
            "properties": {"id": {"type": "integer"}, "class": {"type": "string", "enum": classes}}}
    props = {"candidates": {"type": "array", "items": cand}}
    if with_points:
        props["untinted_writing"] = {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["x", "y"],
            "properties": {"x": {"type": "number"}, "y": {"type": "number"}}}}
    return {"type": "object", "additionalProperties": False, "required": sorted(props), "properties": props}


class Page:
    def __init__(self, cfg: Config, cc: dict, folio: str, words: list[dict], units: list[dict], rng,
                 body_fallback: float):
        self.folio = folio
        self.units_primary = cc["covered"]["methods"][0]
        self.rgb = load_s1(cfg, folio)
        self.score = load_map(cfg.path_of("ink") / "maps" / folio / "S1.png")
        self.body = C.page_body(words, body_fallback)
        self.units = units
        self.covered = C.covered_mask(units, self.score.shape, cc["covered"]["grow_px"])
        p = cc["candidates"]
        self.cands = C.find_candidates(folio, self.score, self.covered, self.body, p)
        zone = C.near_text_zone(self.covered, words, self.body, p)
        for c in self.cands:
            cx, cy = c.centre
            c.far = not zone[int(cy), int(cx)]
        send = [c for c in self.cands if not c.too_large and not c.far]
        ink = self.score >= p["ink_threshold"]
        self.tiles = C.make_tiles(folio, self.score.shape, self.body, ink, cc["tiles"])
        left = C.assign(self.tiles, send)
        if left:  # candidates in low-ink cells: give those cells tiles too
            s = max(int(round(cc["tiles"]["size_body"] * self.body)), 64)
            ov = int(round(cc["tiles"]["overlap_body"] * self.body))
            H, W = self.score.shape
            extra = []
            for c in left:
                cx, cy = c.centre
                x, y = int(cx // s) * s, int(cy // s) * s
                if not any(t.core[:2] == (x, y) for t in self.tiles + extra):
                    core = (x, y, min(x + s, W), min(y + s, H))
                    extra.append(C.Tile(folio, core, (max(x - ov, 0), max(y - ov, 0), min(core[2] + ov, W),
                                                      min(core[3] + ov, H)), 1))
            for t in extra:
                for c in send:
                    cx, cy = c.centre
                    if t.view[0] <= cx < t.view[2] and t.view[1] <= cy < t.view[3]:
                        t.candidates.append(c)
            self.tiles += extra
        self.tiles = C.split_tiles(self.tiles, ink, self.body, cc["tiles"])
        self._plant(cc["calibration"], rng)

    def _plant(self, cal: dict, rng) -> None:
        """Real glyph units shown as if not extracted: outlined (should be judged writing) or unmarked (the
        model should point to them). Only units of one reader (the first in covered.methods)."""
        prim = [u for u in self.units if u["method"] == self.units_primary]
        for t in self.tiles:
            if rng.random() >= cal["tile_share"]:
                continue
            x0, y0, x1, y1 = t.core
            m = int(round(self.body))
            pool = [u for u in prim if u["x_min"] is not None and u["x_min"] >= x0 + m and u["x_max"] <= x1 - m
                    and u["y_min"] >= y0 + m and u["y_max"] <= y1 - m and u["area"] >= 30]
            if len(pool) < 2:
                continue
            pick = rng.choice(len(pool), size=min(len(pool), cal["planted_outlined_per_tile"]
                                                  + cal["planted_unmarked_per_tile"]), replace=False)
            chosen = [pool[i] for i in pick]
            for u in chosen[:cal["planted_outlined_per_tile"]]:
                mk = C.unit_mask(u)
                ys, xs = np.nonzero(mk)
                lx, ly = u["region_x0"] + int(xs.min()), u["region_y0"] + int(ys.min())
                local = mk[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                c = C.Candidate(C.cand_id(self.folio, 1, lx, ly, int(local.sum()), "planted_outlined"), self.folio,
                                lx, ly, local, float("nan"), "planted_outlined", 1, unit_id=u["unit_id"])
                t.candidates.insert(int(rng.integers(0, len(t.candidates) + 1)), c)
            for u in chosen[cal["planted_outlined_per_tile"]:]:
                mk = C.unit_mask(u)
                t.untinted.append({"unit_id": u["unit_id"], "mask": mk, "x0": u["region_x0"], "y0": u["region_y0"],
                                   "bbox": (u["x_min"], u["y_min"], u["x_max"], u["y_max"])})


def _run_calls(judge: Judge, jobs: list[dict], cc: dict) -> list[dict]:
    m = cc["model"]
    est = judge.est_usd(cc["budget"]["est_input_tokens"])

    def one(j):
        try:
            return {**j, **judge.ask(j["prompt"], j["image"], j["schema"], j["repeat"], est)}
        except BudgetExceeded as exc:
            return {**j, "key": None, "parsed": None, "usage": None, "cached": False, "error": f"budget: {exc}"}
        except PlanLimitReached as exc:
            return {**j, "key": None, "parsed": None, "usage": None, "cached": False, "error": f"plan limit: {exc}"}

    with ThreadPoolExecutor(max_workers=m["max_workers"]) as ex:
        return list(ex.map(one, jobs))


def _jobs(page: Page, tiles: list[C.Tile], cc: dict, prompt: str, schema: dict, rnd: int, samples: Path | None,
          tp: dict | None = None, repeats: int | None = None):
    jobs = []
    for ti, t in enumerate(tiles):
        img, scale = C.render(page.rgb, page.covered, t, tp or cc["tiles"])
        if samples is not None:
            samples.mkdir(parents=True, exist_ok=True)
            (samples / f"{page.folio}_r{rnd}_t{ti:03d}.jpg").write_bytes(img)
        for r in range(repeats or cc["model"]["repeats"]):
            jobs.append({"tile": t, "scale": scale, "image": img, "prompt": prompt, "schema": schema,
                         "repeat": r, "round": rnd})
    return jobs


def _points(res: dict) -> list[tuple[float, float]]:
    """Untinted-writing points of one call, in page coordinates."""
    t = res["tile"]
    vx0, vy0, vx1, vy1 = t.view
    out = []
    for p in (res["parsed"] or {}).get("untinted_writing", []):
        x, y = float(p["x"]), float(p["y"])
        if 0 <= x <= 1 and 0 <= y <= 1:
            out.append((vx0 + x * (vx1 - vx0), vy0 + y * (vy1 - vy0)))
    return out


def run(cfg: Config, cc: dict, folios: list[str], dry_run: bool = False, max_tiles: int | None = None,
        samples: Path | None = None):
    chash, vhash = cfg.hash, coverage_hash(cc)
    judge = Judge(cc, cfg.root, dry_run)
    cjudge = Judge(cc, cfg.root, dry_run, model=cc["model"]["confirm_name"], shared=judge)
    words = defaultdict(list)
    for w in pq.read_table(cfg.path_of("words") / "words.parquet", columns=["folio", "word_id", "w", "h", "box_x", "box_y", "box_w", "box_h"], filters=[("folio", "in", folios)]).to_pylist():
        words[w["folio"]].append(w)
    # pages without word boxes: the body over every page of the config, so a page's tiles do not depend on
    # which other pages are in the run (--pages subsets, cache-only reruns)
    body_fallback = C.page_body(pq.read_table(cfg.path_of("words") / "words.parquet",
                                              columns=["w", "h"]).to_pylist(), 0.0)
    cols = ["unit_id", "folio", "method", "threshold", "rle", "region_x0", "region_y0", "region_w", "region_h",
            "x_min", "x_max", "y_min", "y_max", "area"]
    units = defaultdict(list)
    for u in pq.read_table(cfg.path_of("glyphs") / "units.parquet", columns=cols,
                           filters=[("folio", "in", folios)]).to_pylist():
        if u["method"] in cc["covered"]["methods"] and u["threshold"] == cc["covered"]["threshold"]:
            units[u["folio"]].append(u)
    base = {"model": f'{judge.label}+{cjudge.label}', "layer_version": cc["layer_version"], "config_hash": chash,
            "coverage_config_hash": vhash}
    cand_rows, call_rows, cal = [], [], defaultdict(list)
    # One pass per S1 image: folios sharing an image (foldout panels) are checked together, every one's glyph
    # units counting as covered; each candidate is attributed to the folio of the nearest word box.
    groups = defaultdict(list)
    for f in folios:
        groups[cfg.page(f)["s1_image_id"]].append(f)
    for iid, fs in groups.items():
        folio = max(fs, key=lambda f: len(words[f]))  # image named after its folio with most words
        wall = [w for f in fs for w in words[f]]
        centres = np.array([(w["box_x"] + w["box_w"] / 2, w["box_y"] + w["box_h"] / 2) for w in wall]) \
            if wall else np.zeros((0, 2))

        def owner(c: C.Candidate, fs=fs, folio=folio, wall=wall, centres=centres) -> str:
            if len(fs) == 1 or not len(centres):
                return folio
            cx, cy = c.centre
            return wall[int(np.argmin(((centres - (cx, cy)) ** 2).sum(1)))]["folio"]

        # seeded by page name, so a page's planted cases (and its cached calls) do not depend on the page list
        rng = np.random.default_rng([cc["seed"], int(hashlib.sha256(folio.encode()).hexdigest()[:8], 16)])
        page = Page(cfg, cc, folio, wall, [u for f in fs for u in units[f]], rng, body_fallback)
        tiles = page.tiles[:max_tiles] if max_tiles else page.tiles
        log.info("%s: body %.0f px, %d candidates (%d too large), %d tiles sent", folio, page.body,
                 len(page.cands), sum(c.too_large for c in page.cands), len(tiles))
        res1 = _run_calls(judge, _jobs(page, tiles, cc, cc["prompts"]["tile"], schema_for(cc, True), 1, samples), cc)
        # round 2: pointed writing not explained by planted units
        pts = []
        for r in res1:
            for (x, y) in _points(r):
                hit = next((u for u in r["tile"].untinted if _near(u["bbox"], x, y, page.body * 0.5)), None)
                if hit is None:
                    pts.append((x, y))
        known = page.covered.copy()
        for c in page.cands:
            if not c.far and not c.too_large:
                _or(known, c)
        rad = cc["pointed"]["search_radius_body"] * page.body
        within = np.zeros(known.shape, np.uint8)
        for (x, y) in pts:
            cv2.circle(within, (int(x), int(y)), int(rad), 1, -1)
        new = C.find_candidates(folio, page.score, known, page.body, cc["candidates"], rnd=2, origin="pointed",
                                thr=cc["pointed"]["ink_threshold"], within=within > 0) if pts else []
        new = [c for c in new if not c.too_large]
        tiles2 = []
        half = int(round(cc["tiles"]["size_body"] * page.body / 4))
        H, W = known.shape
        for c in new:
            cx, cy = c.centre
            core = (int(max(cx - half, 0)), int(max(cy - half, 0)), int(min(cx + half, W)), int(min(cy + half, H)))
            tiles2.append(C.Tile(folio, core, core, 2, [c]))
        res2 = _run_calls(judge, _jobs(page, tiles2, cc, cc["prompts"]["single"], schema_for(cc, False), 2,
                                       samples), cc) if tiles2 else []
        votes = defaultdict(Counter)
        for r in res1 + res2:
            t = r["tile"]
            got = {}
            for v in (r["parsed"] or {}).get("candidates", []):
                got[int(v["id"])] = v["class"]
            for i, c in enumerate(t.candidates, 1):
                votes[c.cand_id][got.get(i, "missing") if r["parsed"] else "missing"] += 1
            call_rows.append({**base, "folio": folio, "s1_image_id": iid, "call_key": r["key"], "round": r["round"],
                              "tile_x0": t.view[0], "tile_y0": t.view[1], "tile_x1": t.view[2], "tile_y1": t.view[3],
                              "repeat": r["repeat"], "n_candidates": len(t.candidates),
                              "n_untinted_planted": len(t.untinted), "n_points": len(_points(r)) if r["parsed"] else 0,
                              "input_tokens": (r["usage"] or {}).get("input_tokens"),
                              "output_tokens": (r["usage"] or {}).get("output_tokens"),
                              "cached": bool(r["cached"]), "error": r["error"],
                              "model": r.get("answered_by") or base["model"]})
            if r["parsed"]:
                for u in t.untinted:
                    cal[("unmarked", u["unit_id"])].append(any(_near(u["bbox"], x, y, page.body * 0.5)
                                                               for x, y in _points(r)))
        # confirmation: each candidate with writing votes, and each planted outlined unit, alone in a close crop
        planted = [c for t in tiles for c in t.candidates if c.origin == "planted_outlined"]
        uniq = {c.cand_id: c for c in page.cands + new + planted}
        cf = cc["confirm"]
        to_confirm = [c for cid, c in uniq.items() if c.origin == "planted_outlined"
                      or votes.get(cid, Counter())["writing"] >= cf["min_writing_votes"]]
        tiles3 = []
        ctx = int(round(cf["context_body"] * page.body))
        for c in to_confirm:
            x0, y0, x1, y1 = c.bbox
            view = (max(x0 - ctx, 0), max(y0 - ctx, 0), min(x1 + ctx, W), min(y1 + ctx, H))
            tiles3.append(C.Tile(folio, view, view, 3, [c]))
        tp3 = dict(cc["tiles"], upscale_to_px=cf["upscale_to_px"])
        res3 = _run_calls(cjudge, _jobs(page, tiles3, cc, cc["prompts"]["confirm"],
                                       schema_for(cc, False, CONFIRM_CLASSES), 3, samples, tp3, cf["repeats"]),
                          cc) if tiles3 else []
        cvotes = defaultdict(Counter)
        for r in res3:
            t = r["tile"]
            got = {int(v["id"]): v["class"] for v in (r["parsed"] or {}).get("candidates", [])}
            cvotes[t.candidates[0].cand_id][got.get(1, "missing")] += 1
            call_rows.append({**base, "folio": folio, "s1_image_id": iid, "call_key": r["key"], "round": 3,
                              "tile_x0": t.view[0], "tile_y0": t.view[1], "tile_x1": t.view[2], "tile_y1": t.view[3],
                              "repeat": r["repeat"], "n_candidates": 1, "n_untinted_planted": 0, "n_points": 0,
                              "input_tokens": (r["usage"] or {}).get("input_tokens"),
                              "output_tokens": (r["usage"] or {}).get("output_tokens"),
                              "cached": bool(r["cached"]), "error": r["error"],
                              "model": r.get("answered_by") or base["model"]})
        sent = {c.cand_id for t in tiles + tiles2 for c in t.candidates}
        for c in uniq.values():
            v = votes.get(c.cand_id, Counter())
            valid = sum(v[k] for k in CLASSES)
            if c.too_large:
                verdict = "not_sent:too_large"
            elif c.far and c.cand_id not in sent:
                verdict = "not_sent:far"
            elif c.cand_id not in sent:
                verdict = "not_sent"
            elif valid == 0:
                verdict = "no_answer"
            elif c.cand_id in cvotes:  # confirmed: the close-crop verdict decides
                cv = cvotes[c.cand_id]
                cvalid = sum(cv[k] for k in CONFIRM_CLASSES)
                if cvalid == 0:
                    verdict = "no_answer"
                elif cv["writing"] / cvalid >= cc["accept_share"]:
                    verdict = "writing"
                else:
                    verdict = max((k for k in CONFIRM_CLASSES if k != "writing"), key=lambda k: (cv[k], k == "mixed"))
            elif v["writing"] / valid >= cc["accept_share"]:
                verdict = "writing"
            else:
                verdict = max((k for k in CLASSES if k != "writing"), key=lambda k: (v[k], k == "unsure"))
                verdict = verdict if v[verdict] > 0 else "unsure"
            x0, y0, x1, y1 = c.bbox
            cand_rows.append({**base, "folio": owner(c), "s1_image_id": iid, "cand_id": c.cand_id, "round": c.round, "origin": c.origin,
                              "unit_id": c.unit_id, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "area": c.area,
                              "mean_score": None if np.isnan(c.mean_score) else c.mean_score, "rle": rle.encode(c.mask),
                              **{f"n_{k}": v[k] for k in CLASSES}, "n_missing": v["missing"],
                              "n_confirm_writing": cvotes[c.cand_id]["writing"] if c.cand_id in cvotes else None,
                              "n_confirm_mixed": cvotes[c.cand_id]["mixed"] if c.cand_id in cvotes else None,
                              "n_confirm": sum(cvotes[c.cand_id][k] for k in CONFIRM_CLASSES)
                              if c.cand_id in cvotes else None,
                              "round1_verdict": _plain(v, valid, cc), "verdict": verdict})
        log.info("%s: round 1 %d calls, round 2 %d candidates from %d points; spent so far %.2f USD", folio,
                 len(res1), len(new), len(pts), judge.spent)
    return cand_rows, call_rows, dict(cal), judge


def _plain(v: Counter, valid: int, cc: dict) -> str | None:
    """Round 1/2 verdict before confirmation."""
    if valid == 0:
        return None
    if v["writing"] / valid >= cc["accept_share"]:
        return "writing"
    k = max((k for k in CLASSES if k != "writing"), key=lambda k: (v[k], k == "unsure"))
    return k if v[k] > 0 else "unsure"


def _near(bbox, x, y, pad) -> bool:
    x0, y0, x1, y1 = bbox
    return x0 - pad <= x <= x1 + pad and y0 - pad <= y <= y1 + pad


def _or(dst: np.ndarray, c: C.Candidate) -> None:
    x0, y0, x1, y1 = c.bbox
    dst[y0:y1, x0:x1] |= c.mask
