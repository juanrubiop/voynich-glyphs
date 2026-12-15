import numpy as np

from scripts.last_word_located import component_digests


def test_native_fingerprints_are_stable_across_padding_but_require_complete_component():
    mask = np.zeros((8, 10), dtype=bool)
    mask[2:6, 3:6] = True
    mask[0, 7:10] = True
    _, full = component_digests(mask, (50, 20), "word", 0, 2)
    _, trimmed = component_digests(mask[1:, 1:8], (51, 21), "word", 0, 2)
    _, wrong_position = component_digests(mask, (50, 20), "word", 1, 2)
    _, clipped = component_digests(mask[:, 4:], (54, 20), "word", 0, 2)
    assert len(full) == 1
    assert set(full) == set(trimmed)
    assert set(full).isdisjoint(wrong_position)
    assert not clipped
