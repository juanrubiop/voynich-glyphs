import numpy as np
import pytest

from voynich_glyphs.labels.attachments import _display_box, _parameters, attachment_crop
from voynich_glyphs.recover.attach import Box, Part, part_hash
from voynich_glyphs.recover.run import recover_hash


def test_crop_tints_only_the_assigned_pixels_at_the_page_edge():
    page = np.full((18, 30, 3), 100, np.uint8)
    mask = np.array([[True, False], [False, True]])
    row = {"box": Box("w", 0, 0, 15, 11), "part": Part("w", "p", 1, 3, mask)}
    options = {"attachments": {"pad_px": 3, "tint_rgb": [200, 0, 100], "tint_alpha": 0.5,
                               "box_rgb": [0, 10, 250], "box_width_px": 1, "box_corner_px": 2}}
    shown = np.array(attachment_crop(page, row, options))
    assert shown.shape == (14, 18, 3)
    assert np.all(shown[3:5, 1:3][mask] == [150, 50, 100])
    assert np.all(shown[3:5, 1:3][~mask] == [100, 100, 100])
    assert np.all(page == 100)


def test_part_hash_identifies_exact_pixels_and_position():
    m = np.eye(2, dtype=bool)
    h = part_hash(Part("w", "p", 1, 1, m))
    assert part_hash(Part("w", "p", 1, 1, m.copy())) == h
    assert part_hash(Part("w", "p", 2, 1, m)) != h
    assert part_hash(Part("w", "p", 1, 1, ~m)) != h
    assert part_hash(Part("w", "p", 1, 1, m.reshape(1, 4))) != h


def test_zero_width_word_box_uses_ink_extent_for_display():
    word = {"word_id": "w", "box_x": 80, "box_y": 100, "box_w": 0, "box_h": 20,
            "x": 74, "y": 105, "w": 16, "h": 18}
    assert _display_box(word) == Box("w", 74, 105, 90, 123)
    assert _display_box({**word, "box_w": 15}) == Box("w", 80, 100, 95, 120)


def test_replay_reads_parameters_for_both_generations_of_l10(tmp_path):
    import yaml

    original = {"attach": {"min_part_px": 20}, "pieces": {}}
    path = tmp_path / "recover.yaml"
    path.write_text(yaml.safe_dump({**original, "attachment_review": {"enabled": False}}))
    options = {"recover_config": path.name}
    assert _parameters(tmp_path, {"recover_config_hash": recover_hash(original)}, options) == original["attach"]
    assert _parameters(tmp_path, {"attachment_parameters": {"min_part_px": 30}}, options) == {"min_part_px": 30}
    with pytest.raises(ValueError, match="original L10"):
        _parameters(tmp_path, {"recover_config_hash": "different"}, options)
