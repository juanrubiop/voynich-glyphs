import tarfile

import pytest

from scripts import answers_bundle

KEY = "ab" + "0" * 62


def test_bundle_keeps_answers_files_and_evidence(tmp_path):
    root = tmp_path / "repo"
    (root / "c" / "ab").mkdir(parents=True)
    (root / "c" / "ab" / f"{KEY}.json").write_text('{"parsed": 1}')
    (root / "data").mkdir()
    (root / "data" / "view.jpg").write_bytes(b"jpg")
    (root / "reviews.yaml").write_text("source: data/view.jpg\n")
    log = tmp_path / "answers.log"
    (root / "data" / "list.txt").write_text(KEY)
    log.write_text(f"{root}/c/ab/{KEY}.json\n{root}/c/ab/{KEY}.json\n")
    cfg = {"caches": ["c"], "files": ["data/list.txt"], "evidence_from": "reviews.yaml"}
    out = tmp_path / "bundle.tar.gz"
    assert answers_bundle.build(cfg, log, root, out) == {"answers": 1, "files": 1, "evidence": 1,
                                                       "bytes": out.stat().st_size}
    with tarfile.open(out) as tar:
        assert sorted(tar.getnames()) == ["ANSWERS.tsv", f"c/ab/{KEY}.json", "data/list.txt", "data/view.jpg"]
    log.write_text(f"/elsewhere/{KEY}.json\n")
    with pytest.raises(ValueError, match="outside the configured caches"):
        answers_bundle.build(cfg, log, root, out)
