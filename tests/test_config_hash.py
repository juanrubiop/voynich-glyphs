from voynich_glyphs.config import hash_config


def test_operational_settings_do_not_change_the_hash():
    base = {"paths": {"release": "data/release"}, "strokes": {"workers": 4, "min_px": 3},
            "model": {"name": "m", "max_workers": 4, "timeout_s": 180},
            "nested": {"judge": {"budget": {"max_usd": 10}, "repeats": 3}},
            "build": {"heavy_lock": "a", "min_available_gib": 18, "labels": {"max_workers": 2}},
            "release": {"private": True, "licences": {"data": "x"}}, "fetch": {"max_retries": 6}}
    ops = {"strokes": {"workers": 8, "min_px": 3},
           "model": {"name": "m", "max_workers": 1, "timeout_s": 60},
           "nested": {"judge": {"budget": {"max_usd": 99}, "repeats": 3}},
           "build": {"heavy_lock": "b", "min_available_gib": 4, "labels": {"max_workers": 8}},
           "release": {"private": False, "licences": {"data": "CC BY 4.0"}}, "fetch": {"max_retries": 1}}
    assert hash_config(base) == hash_config({**base, **ops})
    assert hash_config(base) == hash_config({k: v for k, v in base.items() if k not in ("release", "fetch")})


def test_computed_settings_and_lookalike_paths_still_change_the_hash():
    base = {"paths": {"release": "data/release"}, "strokes": {"workers": 4, "min_px": 3},
            "model": {"name": "m", "repeats": 3}, "batch": {"size": 8}}
    for changed in ({"paths": {"release": "elsewhere"}}, {"strokes": {"workers": 4, "min_px": 4}},
                    {"model": {"name": "m", "repeats": 5}}, {"batch": {"size": 4}},
                    {"model": {"name": "m", "repeats": 3, "my_max_workers": 1}}):
        assert hash_config(base) != hash_config({**base, **changed})
