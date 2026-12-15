import json
import multiprocessing
import os
import sys

import numpy as np
import pytest

from voynich_glyphs.coverage import candidates as C
from voynich_glyphs.coverage.llm import Judge
from voynich_glyphs.coverage.run import schema_for

P = {"ink_threshold": 0.35, "min_component_px": 5, "min_area_body2": 0.0, "min_uncovered_fraction": 0.6,
     "group_gap_px": 4, "max_extent_body": 6.0, "near_text_body": 1.0}


def test_candidates_skip_covered_ink_group_close_pieces_and_flag_large():
    score = np.zeros((100, 200), np.float32)
    score[10:20, 10:20] = 0.9          # covered glyph
    score[10:20, 40:44] = 0.9          # uncovered piece ...
    score[10:20, 46:50] = 0.9          # ... and a close neighbour: one candidate
    score[60:62, 5:195] = 0.9          # long line: too large
    score[40:42, 100:102] = 0.9        # speck below min_component_px
    cov = np.zeros_like(score, bool)
    cov[8:22, 8:22] = True
    cands = C.find_candidates("f", score, cov, 10.0, P)
    small = [c for c in cands if not c.too_large]
    assert len(small) == 1 and small[0].area == 80 and small[0].bbox == (40, 10, 50, 20)
    assert sum(c.too_large for c in cands) == 1


def test_assign_outlines_in_every_view_and_split_dense_tiles():
    ink = np.ones((200, 200), bool)
    tiles = [C.Tile("f", (0, 0, 100, 100), (0, 0, 120, 120), 1), C.Tile("f", (100, 0, 200, 100), (80, 0, 200, 120), 1)]
    c = C.Candidate("a", "f", 95, 50, np.ones((4, 4), bool), 0.9, "uncovered", 1)
    assert C.assign(tiles, [c]) == [] and all(c in t.candidates for t in tiles)
    many = [C.Candidate(str(i), "f", 10 + 20 * (i % 4), 10 + 20 * (i // 4), np.ones((3, 3), bool), 0.9, "uncovered", 1)
            for i in range(16)]
    t = C.Tile("f", (0, 0, 100, 100), (0, 0, 100, 100), 1, list(many))
    out = C.split_tiles([t], ink, 10.0, {"overlap_body": 0.0, "max_outlines": 5, "min_split_body": 1.0,
                                         "min_ink_px": 4})
    assert len(out) == 4 and all(len(s.candidates) == 4 for s in out)


def test_render_returns_jpeg_and_scale():
    rgb = np.full((100, 100, 3), 200, np.uint8)
    cov = np.zeros((100, 100), bool)
    t = C.Tile("f", (0, 0, 100, 100), (0, 0, 100, 100), 1,
               [C.Candidate("a", "f", 40, 40, np.ones((10, 10), bool), 0.9, "uncovered", 1)])
    tp = {"upscale_to_px": 400, "covered_tint_rgb": [0, 160, 0], "covered_tint_alpha": 0.4, "outline_rgb": [230, 0, 200],
          "outline_pad_px": 2, "label_scale": 0.6, "jpeg_quality": 90}
    img, s = C.render(rgb, cov, t, tp)
    assert img[:2] == b"\xff\xd8" and s == 4.0


def test_judge_reads_cache_and_dry_run_makes_no_call(tmp_path):
    cc = {"model": {"name": "m", "detail": "high", "max_output_tokens": 10, "reasoning_effort": None,
                    "max_retries": 0, "timeout_s": 1},
          "budget": {"max_usd": 1.0, "prices": {"m": [1.0, 2.0]}},
          "paths": {"cache": "cache"}}
    j = Judge(cc, tmp_path, dry_run=True)
    schema = schema_for(cc, True)
    assert j.ask("p", b"img", schema, 0, 0.0)["error"] == "dry_run"
    k = j.key("p", b"img", schema, 0)
    assert k != j.key("p", b"img", schema, 1)
    (tmp_path / "cache" / k[:2]).mkdir(parents=True)
    (tmp_path / "cache" / k[:2] / f"{k}.json").write_text(json.dumps(
        {"model": "m", "parsed": {"candidates": [], "untinted_writing": []},
         "usage": {"input_tokens": 1000, "output_tokens": 500}}))
    r = j.ask("p", b"img", schema, 0, 0.0)
    assert r["cached"] and r["parsed"] == {"candidates": [], "untinted_writing": []}
    j2 = Judge(cc, tmp_path, dry_run=True)
    assert j2.spent == pytest.approx(0.002)
    other = Judge(cc, tmp_path, dry_run=True, model="m", shared=j2)
    assert other.acct is j2 and other.spent == pytest.approx(0.002)


def _request_contended_key(root, misses, results):
    class FakeJudge(Judge):
        first_lookup = True

        def _cached(self, path):
            hit = super()._cached(path)
            if self.first_lookup:
                self.first_lookup = False
                assert hit is None
                misses.wait(timeout=10)  # both processes have already observed the same miss
            return hit

        def _codex_call(self, prompt, image, schema):
            pid = str(os.getpid())
            (root / f"backend-{pid}").touch()
            return {"vote": pid}, {}, pid

    cc = {"model": {"backend": "codex_exec", "name": "m", "detail": "high", "max_output_tokens": 10,
                    "reasoning_effort": None, "codex": {"binary": sys.executable}},
          "budget": {"prices": {}}, "paths": {"cache": "cache"}}
    results.put(FakeJudge(cc, root).ask("p", b"img", {}, 0, 0.0))


def test_codex_concurrent_misses_call_once_and_return_the_persisted_answer(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    misses, results = ctx.Barrier(2), ctx.Queue()
    processes = [ctx.Process(target=_request_contended_key, args=(tmp_path, misses, results)) for _ in range(2)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=20)
        assert process.exitcode == 0
    replies = [results.get(timeout=1) for _ in processes]
    assert len(list(tmp_path.glob("backend-*"))) == 1
    assert sorted(r["cached"] for r in replies) == [False, True]
    path, = (tmp_path / "cache").glob("*/*.json")
    assert replies[0]["parsed"] == replies[1]["parsed"] == json.loads(path.read_text())["parsed"]


def test_api_backend_reuses_cached_codex_answer_only_when_configured(tmp_path):
    codex = {"binary": "codex", "instructions": "i", "disable": ["x"], "config": ["a=b"]}
    model = {"name": "m", "detail": "high", "max_output_tokens": 10, "reasoning_effort": None,
             "max_retries": 0, "timeout_s": 1, "codex": codex}
    cc = {"model": model, "budget": {"max_usd": 1.0, "prices": {"m": [1.0, 2.0]}}, "paths": {"cache": "cache"}}
    j = Judge(cc, tmp_path, dry_run=True)
    kc = j.key("p", b"img", {}, 0, backend="codex_exec")
    assert kc != j.key("p", b"img", {}, 0)
    (tmp_path / "cache" / kc[:2]).mkdir(parents=True)
    (tmp_path / "cache" / kc[:2] / f"{kc}.json").write_text(json.dumps(
        {"model": "codex_exec:m", "parsed": {"ok": 1}, "usage": {"input_tokens": 9000, "output_tokens": 50}}))
    assert j.ask("p", b"img", {}, 0, 0.0)["error"] == "dry_run"
    reuse = {**cc, "model": {**model, "reuse_codex_cache": True}}
    r = Judge(reuse, tmp_path, dry_run=True).ask("p", b"img", {}, 0, 0.0)
    assert r["cached"] and r["parsed"] == {"ok": 1} and r["answered_by"] == "codex_exec:m"
    assert Judge(reuse, tmp_path, dry_run=True).spent == 0.0


def test_answer_log_records_cache_hits_only(tmp_path, monkeypatch):
    cc = {"model": {"name": "m", "detail": "high", "max_output_tokens": 10, "reasoning_effort": None,
                    "max_retries": 0, "timeout_s": 1},
          "budget": {"max_usd": 1.0, "prices": {"m": [1.0, 2.0]}}, "paths": {"cache": "cache"}}
    log_file = tmp_path / "answers.log"
    monkeypatch.setenv("VOYNICH_ANSWER_LOG", str(log_file))
    j = Judge(cc, tmp_path, dry_run=True)
    assert j.ask("p", b"img", {}, 0, 0.0)["error"] == "dry_run"
    assert not log_file.exists()
    k = j.key("p", b"img", {}, 0)
    hit = tmp_path / "cache" / k[:2] / f"{k}.json"
    hit.parent.mkdir(parents=True)
    hit.write_text(json.dumps({"model": "m", "parsed": {"ok": 1}, "usage": {"input_tokens": 1, "output_tokens": 1}}))
    assert j.ask("p", b"img", {}, 0, 0.0)["cached"]
    assert log_file.read_text().splitlines() == [str(hit.resolve())]
