from __future__ import annotations

import hashlib
import http.server
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

from voynich_glyphs.config import Config, hash_config
from voynich_glyphs.schema import SchemaError, load_schema, to_table
from voynich_glyphs.sources import manifest, s1, s2
from voynich_glyphs.sources.common import ChecksumMismatch, Context, Pins, acquire
from voynich_glyphs.sources.http import FetchError, Fetcher, QuotaExceeded

REPO = Path(__file__).resolve().parents[1]
PAYLOAD = bytes(range(256)) * 4096  # 1 MiB


# -- config -------------------------------------------------------------------
def test_config_hash_ignores_key_order():
    assert hash_config({"a": 1, "b": [1, 2]}) == hash_config({"b": [1, 2], "a": 1})
    assert hash_config({"a": 1}) != hash_config({"a": 2})


def test_pilot_config_loads():
    cfg = Config.load(REPO / "configs" / "pilot.yaml")
    assert len(cfg.pilot_folios) == 15
    assert len(set(cfg.pilot_folios)) == 15
    assert sum(p["s2"] for p in cfg["pilot"]) == 10


# -- S2 parsing ---------------------------------------------------------------
LISTING = """
<div class="flip-entry" id="entry-AAA" tabindex="0" role="link"><div class="flip-entry-info">
<a href="https://drive.google.com/drive/folders/AAA" target="_blank"><div class="flip-entry-title">Voynich_070v1</div></a></div></div>
<div class="flip-entry" id="entry-BBB" tabindex="0" role="link"><div class="flip-entry-info">
<a href="https://drive.google.com/file/d/BBB/view?usp=drive_web" target="_blank"><div class="flip-entry-title">READ ME.pdf</div></a></div></div>
"""


def test_parse_listing():
    assert s2.parse_listing(LISTING) == [("AAA", "Voynich_070v1", True), ("BBB", "READ ME.pdf", False)]


@pytest.mark.parametrize(
    "name,folio",
    [
        ("Voynich_001r", "f1r"),
        ("Voynich_070v1", "f70v1"),
        ("Voynich_08r_PSC.tif", "f8r"),
        ("Voynich_102v1_PSC.jpg", "f102v1"),
        ("Voynich_1r+MB365UV_007_F.tif", "f1r"),
        ("READ ME.pdf", None),
    ],
)
def test_folio_of(name, folio):
    assert s2.folio_of(name) == folio


def test_band_id_kept_verbatim():
    assert s2.band_id("Voynich_1r+MB365UV_007_F.tif") == "MB365UV_007_F"
    assert s2.band_id("Voynich_08r_PSC.tif") is None


# -- S1 parsing ---------------------------------------------------------------
def test_iiif_max_full_size_allowed():
    info = {"width": 3000, "height": 4000, "sizes": [{"width": 1500, "height": 2000}],
            "profile": ["level2", {"formats": ["jpg", "tif"], "maxArea": 12_000_000}]}
    got = s1.iiif_max(info)
    assert (got["iiif_max_width"], got["iiif_max_height"]) == (3000, 4000)
    assert got["iiif_formats"] == ["jpg", "tif"]


def test_iiif_max_capped_by_area():
    info = {"width": 3000, "height": 4000, "sizes": [{"width": 1500, "height": 2000}],
            "profile": ["level2", {"maxArea": 5_000_000}]}
    got = s1.iiif_max(info)
    assert not got["iiif_full_size_allowed"]
    assert (got["iiif_max_width"], got["iiif_max_height"]) == (1500, 2000)


def test_canvas_index():
    canvas = {"id": "c1", "label": {"none": ["1r"]}, "items": [{"items": [{"body": {
        "service": [{"@id": "https://x/iiif/2/1006076"}]}}]}]}
    idx = s1.canvas_index({"items": [canvas]})
    assert list(idx) == ["1006076"]
    assert s1.canvas_label(idx["1006076"]) == "1r"


# -- downloading --------------------------------------------------------------
class RangeHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        data = PAYLOAD
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].rstrip("-"))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            body = data[start:]
        else:
            self.send_response(200)
            body = data
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class HTTPStream:
    """The client and test handler exchange real HTTP request and response bytes in memory."""

    def __init__(self, handler=None, incoming=b""):
        self.handler = handler
        self.incoming = incoming
        self.outgoing = BytesIO()

    def sendall(self, data):
        self.outgoing.write(data)

    def makefile(self, mode, buffering=-1):
        assert mode == "rb"
        if self.handler is None:
            return BytesIO(self.incoming)
        peer = HTTPStream(incoming=self.outgoing.getvalue())
        self.handler(peer, ("127.0.0.1", 80), None)
        peer.outgoing.seek(0)
        return peer.outgoing

    def close(self):
        pass

    def settimeout(self, timeout):
        pass


@pytest.fixture
def serve(monkeypatch):
    from urllib3.connection import HTTPConnection

    def start(handler):
        monkeypatch.setattr(HTTPConnection, "_new_conn", lambda conn: HTTPStream(handler))
        return "http://127.0.0.1/file.bin"

    return start


@pytest.fixture
def server(serve):
    return serve(RangeHandler)


@pytest.fixture
def ctx(tmp_path):
    cfg = Config.load(REPO / "configs" / "pilot.yaml", root=tmp_path)
    fetch = dict(cfg["fetch"], min_interval_s={"default": 0.0}, max_retries=1, backoff_base_s=0.0)
    return Context(cfg, Fetcher(fetch))


def test_download_resumes_from_part(ctx, server):
    dest = ctx.raw / "x" / "file.bin"
    dest.parent.mkdir(parents=True)
    dest.with_name("file.bin.part").write_bytes(PAYLOAD[:1000])
    sha, size, _ = acquire(ctx, key="x/file.bin", url=server, previous={})
    assert dest.read_bytes() == PAYLOAD
    assert sha == hashlib.sha256(PAYLOAD).hexdigest() and size == len(PAYLOAD)
    assert ctx.pins.get("x/file.bin")["sha256"] == sha
    assert json.loads(ctx.pins.path.read_text())["files"]["x/file.bin"]["sha256"] == sha


def test_existing_file_verified_without_download(ctx):
    dest = ctx.raw / "y.bin"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"abc")
    ctx.pins.add("y.bin", hashlib.sha256(b"abc").hexdigest(), 3, "http://unused.invalid/")
    sha, size, _ = acquire(ctx, key="y.bin", url="http://unused.invalid/", previous={})
    assert size == 3


def test_pin_mismatch_is_fatal(ctx, server):
    ctx.pins.add("z.bin", "0" * 64, 1, server)
    with pytest.raises(ChecksumMismatch):
        acquire(ctx, key="z.bin", url=server, previous={})
    assert not (ctx.raw / "z.bin").exists()


def test_pins_roundtrip(tmp_path):
    p = Pins(tmp_path / "lock.json")
    p.add("b", "1" * 64, 1, "u")
    p.add("a", "2" * 64, 2, "u")
    assert list(Pins(tmp_path / "lock.json").entries) == ["a", "b"]


# -- manifest -----------------------------------------------------------------
def test_inspect_tiff_and_jpeg(tmp_path):
    tif = tmp_path / "band.tif"
    tifffile.imwrite(tif, np.zeros((20, 30), dtype=np.uint16))
    got = manifest.inspect(tif)
    assert (got["format"], got["width"], got["height"], got["bit_depth"]) == ("TIFF", 30, 20, 16)
    assert got["lossy"] is False

    jpg = tmp_path / "rgb.jpg"
    Image.new("RGB", (8, 6)).save(jpg)
    got = manifest.inspect(jpg)
    assert (got["format"], got["width"], got["samples_per_pixel"], got["lossy"]) == ("JPEG", 8, 3, True)


def test_schema_rejects_null_in_required_column():
    schema, doc = load_schema(REPO / "schemas" / "l0_sources.v1.json")
    row = dict.fromkeys(schema.names)
    with pytest.raises(SchemaError):
        to_table([row], schema)


def test_pins_merge_across_instances(tmp_path):
    a, b = Pins(tmp_path / "lock.json"), Pins(tmp_path / "lock.json")
    a.add("x", "1" * 64, 1, "u")
    b.add("y", "2" * 64, 2, "u")
    assert set(Pins(tmp_path / "lock.json").entries) == {"x", "y"}
    a.remove("x")
    assert set(Pins(tmp_path / "lock.json").entries) == {"y"}


class HtmlHandler(RangeHandler):
    def do_GET(self):  # noqa: N802
        body = b"<!DOCTYPE html><html>preparing</html>"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_html_instead_of_tiff_is_rejected(ctx, serve):
    with pytest.raises(FetchError):
        acquire(ctx, key="s1/1.tif", url=serve(HtmlHandler), previous={})
    assert not (ctx.raw / "s1" / "1.tif").exists()
    assert ctx.pins.get("s1/1.tif") is None


class QuotaHandler(RangeHandler):
    calls = 0

    def do_GET(self):  # noqa: N802
        QuotaHandler.calls += 1
        body = b"<html><title>Google Drive - Quota exceeded</title>Too many users have viewed or downloaded this file recently.</html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_drive_quota_page_fails_fast(ctx, serve):
    with pytest.raises(QuotaExceeded):
        acquire(ctx, key="s2/a.tif", url=serve(QuotaHandler), previous={}, expect_attachment=True)
    assert QuotaHandler.calls == 1


def test_config_extends_and_include_merge(tmp_path):
    from voynich_glyphs.config import Config

    (tmp_path / "base.yaml").write_text("a: 1\nnested: {x: 1, y: 2}\npilot: [{folio: f1r}]\n")
    (tmp_path / "pages.yaml").write_text("pilot: [{folio: f1r}, {folio: f101r, box_folio: f101r1}]\n")
    (tmp_path / "child.yaml").write_text("extends: base.yaml\ninclude: [pages.yaml]\nnested: {y: 3}\n")
    c = Config.load(tmp_path / "child.yaml")
    assert c["a"] == 1 and c["nested"] == {"x": 1, "y": 3}
    assert c.pilot_folios == ["f1r", "f101r"]
    assert c.box_folio("f101r") == "f101r1" and c.box_folio("f1r") == "f1r"
    assert c.hash != Config.load(tmp_path / "base.yaml").hash
