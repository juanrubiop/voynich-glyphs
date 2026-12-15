from collections import Counter
import threading
import time

import pytest

from voynich_glyphs.labels import judging as j


def test_mix_plants_blind_slots_and_uneven_last_batch():
    free = list(range(22))
    plants = list(range(50, 55))
    result = list(j.mix_plants(free, plants, 8, 41))
    assert result == list(j.mix_plants(free, plants, 8, 41))
    assert [len(r) for r in result] == [8, 8, 8, 3]
    assert all(any(v in plants for v in rows) and any(v in free for v in rows) for rows in result)
    assert Counter(v for row in result for v in row) == Counter(free + plants)


def test_missing_or_split_votes_do_not_exclude_ink():
    for votes, verdict in [([], "no_answer"), (["other"], "no_majority"),
                           (["other", "unsure", "word_ink"], "no_majority"), (["unsure"] * 2, "unsure")]:
        result = j.majority(votes, 3)
        assert result == verdict
        assert j.attachment_decision(votes, 3) == "review"
    assert j.majority(["A1", "A2", "A1"], 3) == "A1"
    assert j.attachment_decision(["word_ink"] * 2, 3) == "keep"
    assert j.attachment_decision(["drawing", "other", "word_ink"], 3) == "reject"


class ToyJudge:
    dry_run = False

    def __init__(self):
        self.lock = threading.Lock()
        self.active = self.peak = 0

    def ask(self, prompt, image, schema, repeat, est):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.005)
        with self.lock:
            self.active -= 1
        return {"error": None, "parsed": dict.fromkeys(schema["required"], "A1")}


def test_repeats_keep_batch_identity_and_respect_worker_limit():
    model = {"repeats": 3, "max_workers": 2, "max_retries": 0}
    judge = ToyJudge()
    groups = [["first", "second"], ["third"]]
    tasks = (("units", rows, b"image", ["A1"]) for rows in groups)
    res = list(j.judge_batches(judge, tasks, {"model": model, "prompts": {"units": "read"}}))
    assert sorted((rows[0], i) for _, rows, i, _ in res) == [(rows[0], i) for rows in groups for i in range(3)]
    assert judge.peak <= 2
    with pytest.raises(ValueError):
        list(j.judge_batches(judge, [], {"model": dict(model, max_workers=9)}))
