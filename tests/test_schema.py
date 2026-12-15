def test_execution_columns_are_not_stored():
    from voynich_glyphs.schema import stored
    rows = [{"call_key": "k", "cached": True, "error": None}]
    assert stored(rows) == [{"call_key": "k", "error": None}]
    assert rows[0]["cached"] is True  # the in-memory rows keep it for logs and reports
