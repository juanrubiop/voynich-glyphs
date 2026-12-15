"""Local glyph viewer. Build the private whole-manuscript demo with:

    python -m voynich_glyphs.viewer.demo --config configs/manuscript_v3.yaml --viewer configs/viewer_manuscript_v3.yaml

For the original three-page pilot demo:

    python -m voynich_glyphs.viewer.demo --config configs/pilot.yaml --viewer configs/viewer.yaml

Built from the layer outputs (never edited by hand): for each page, the S1 scan, and a glyph layer made of the
L5 glyph units cut out of the scan with their real pixels. A unit's mask (threshold 0.5) is grown by a few
pixels and its opacity follows the L3 ink score, so the cut-outs keep the soft edges of the ink. Units come from
the primary reader (RF), falling back to the other readers for words it did not segment. A second glyph layer
tints each unit by its STA family. Hovering shows the unit's label (STA code and Eva), the reader and the word.

The pilot output is one self-contained HTML file under paths.qa/viewer. The reviewed viewer loads
one folio at a time from the local demo directory. Both contain scan pixels and stay private.
"""

from __future__ import annotations

import argparse
import base64
import colorsys
import html
import json
import logging
import sys
import zipfile
from collections import defaultdict

import cv2
import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.images import load_s1
from voynich_glyphs.ink.run import load_map
from voynich_glyphs.ivtff.bitrans import Rules

log = logging.getLogger(__name__)


def sta_to_eva(cfg: Config) -> dict[str, str]:
    """STA code -> Eva string, from the STA-to-Eva rules file used by the transcription tables."""
    tc = cfg["transcription_tables"]
    name, _ = tc["chains"]["RF"]["eva"][0]
    with zipfile.ZipFile(cfg.path_of("raw") / tc["rules_archive"]) as z:
        rules = Rules.parse(z.read(name).decode("latin-1"), 1)
    return {r.source: r.targets[0] for r in rules.rules}


def family_colours(families: list[str], sat: float, val: float) -> dict[str, tuple[int, int, int]]:
    """Distinct RGB colours spread around the hue circle, one per STA family."""
    fams = sorted(families)
    out = {}
    for i, f in enumerate(fams):
        r, g, b = colorsys.hsv_to_rgb((i * 0.618034) % 1.0, sat, val)
        out[f] = (int(255 * r), int(255 * g), int(255 * b))
    return out


def _b64(img: np.ndarray, ext: str, params: list[int]) -> str:
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError("image encoding failed")
    mime = "image/jpeg" if ext == ".jpg" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def recovered_units(cfg: Config, folio: str) -> list[dict]:
    """L9 candidates with an accepted verdict, shaped like L5 units (unlabelled, method "recovered")."""
    rc = cfg.data["viewer"].get("recovered")
    if not rc or not (cfg.root / rc["table"]).exists():
        return []
    out = []
    for c in pq.read_table(cfg.root / rc["table"], filters=[("folio", "=", folio)]).to_pylist():
        if c["verdict"] in rc["verdicts"] and c["origin"] != "planted_outlined":
            out.append({"rle": c["rle"], "region_x0": c["x0"], "region_y0": c["y0"], "region_w": c["x1"] - c["x0"],
                        "region_h": c["y1"] - c["y0"], "x_min": c["x0"], "y_min": c["y0"], "x_max": c["x1"],
                        "y_max": c["y1"], "family": None, "label": None, "method": "recovered", "word_id": None,
                        "position": 0})
    return out


def page_layers(cfg: Config, folio: str, units: list[dict], words: dict[str, dict], eva: dict[str, str]):
    vc = cfg.data["viewer"]
    rgb = load_s1(cfg, folio)
    h, w = rgb.shape[:2]
    maps = {r["source"]: r for r in pq.read_table(cfg.path_of("ink") / "maps.parquet").to_pylist()
            if r["folio"] == folio}
    score = load_map(cfg.path_of("ink") / maps["S1"]["path"])

    # choose, per word, the units of the first reader in preference order that segmented it
    by_word = defaultdict(lambda: defaultdict(list))
    for u in units:
        by_word[u["word_id"]][u["method"]].append(u)
    chosen = []
    for wid, per in by_word.items():
        for m in vc["reader_preference"]:
            if per.get(m):
                chosen += sorted(per[m], key=lambda u: u["position"])
                break
    chosen += recovered_units(cfg, folio)

    idx = np.zeros((h, w), np.int32)  # 1 + index into ``chosen``; 0 = no glyph
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * vc["grow_px"] + 1,) * 2)
    for k, u in enumerate(chosen):
        m = rle.decode(u["rle"], (u["region_h"], u["region_w"]))
        m = cv2.dilate(m.astype(np.uint8), grow) > 0
        y0, x0 = u["region_y0"], u["region_x0"]
        sub = idx[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
        sub[m[:sub.shape[0], :sub.shape[1]] & (sub == 0)] = k + 1
    alpha = np.where(idx > 0, np.clip(score / vc["full_opacity_score"], 0, 1), 0).astype(np.float32)

    fams = family_colours({u["family"] for u in chosen if u["family"]}, vc["tint_saturation"], vc["tint_value"])
    lut = np.zeros((len(chosen) + 1, 3), np.float32)
    for k, u in enumerate(chosen):
        lut[k + 1] = (vc["recovered"]["rgb"] if u["method"] == "recovered"
                      else fams.get(u["family"], vc["unlabelled_rgb"]))
    tint = lut[idx]

    s = vc["scale"]
    size = (int(round(w * s)), int(round(h * s)))

    def rgba(colour: np.ndarray) -> np.ndarray:
        # premultiplied resize, then back to straight alpha (avoids dark fringes)
        pre = np.dstack([colour * alpha[..., None], alpha * 255]).astype(np.float32)
        small = cv2.resize(pre, size, interpolation=cv2.INTER_AREA)
        a = small[..., 3:4]
        col = np.where(a > 0, small[..., :3] / np.maximum(a / 255, 1e-6), 0)
        out = np.dstack([col, a]).clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_RGBA2BGRA)

    scan = cv2.cvtColor(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
    natural = rgba(rgb.astype(np.float32))
    tinted = rgba(tint)
    boxes = []
    for u in chosen:
        if u["x_min"] is None:
            continue
        wr = words.get(u["word_id"], {})
        reader = u["method"].lower()
        boxes.append([round(u["x_min"] * s, 1), round(u["y_min"] * s, 1), round(u["x_max"] * s, 1),
                      round(u["y_max"] * s, 1), u["label"] or "", eva.get(u["label"] or "", "?"), u["method"],
                      " ".join(wr.get(f"{reader}_words") or []) or (wr.get("it_word") or ""),
                      wr.get("line_id") or ""])
    jq = [cv2.IMWRITE_JPEG_QUALITY, vc["jpeg_quality"]]
    pq_ = [cv2.IMWRITE_PNG_COMPRESSION, 9]
    legend = [[f, "#%02x%02x%02x" % c] for f, c in sorted(fams.items())]
    if any(u["method"] == "recovered" for u in chosen):
        legend.append(["recovered (coverage check)", "#%02x%02x%02x" % tuple(vc["recovered"]["rgb"])])
    return {"folio": folio, "w": size[0], "h": size[1], "scan": _b64(scan, ".jpg", jq),
            "natural": _b64(natural, ".png", pq_), "tinted": _b64(tinted, ".png", pq_), "units": boxes,
            "legend": legend, "n_units": len(chosen),
            "readers": {m: sum(1 for u in chosen if u["method"] == m) for m in vc["reader_preference"] + ["recovered"]}}


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Glyph layer demo</title>
<style>
:root { --bg:#f4f1ea; --fg:#222; --muted:#6b6b6b; --panel:#fffdf8; --line:#d8d2c4; --accent:#7a4b21; }
@media (prefers-color-scheme: dark) { :root { --bg:#1d1c1a; --fg:#eee; --muted:#a8a39a; --panel:#2a2825; --line:#45413a; --accent:#d6a46b; } }
* { box-sizing:border-box; }
body { margin:0; font:15px/1.4 system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--fg); }
header { position:sticky; top:0; z-index:5; display:flex; flex-wrap:wrap; gap:14px 22px; align-items:center;
  padding:10px 16px; background:var(--panel); border-bottom:1px solid var(--line); }
h1 { font-size:16px; margin:0; font-weight:600; }
.tabs button, .seg button { border:1px solid var(--line); background:transparent; color:var(--fg); padding:5px 11px; cursor:pointer; font:inherit; }
.tabs button { border-radius:6px; margin-right:4px; }
.tabs button.on, .seg button.on { background:var(--accent); color:#fff; border-color:var(--accent); }
.seg button:first-child { border-radius:6px 0 0 6px; } .seg button:last-child { border-radius:0 6px 6px 0; }
.switch { display:inline-flex; align-items:center; gap:8px; cursor:pointer; user-select:none; }
.switch input { display:none; }
.knob { width:42px; height:24px; border-radius:12px; background:#bbb; position:relative; transition:.15s; }
.knob::after { content:""; position:absolute; top:3px; left:3px; width:18px; height:18px; border-radius:50%; background:#fff; transition:.15s; }
.switch input:checked + .knob { background:var(--accent); }
.switch input:checked + .knob::after { left:21px; }
.stage { padding:16px; overflow:auto; }
.page { position:relative; margin:0 auto; background:#fbf8f1; box-shadow:0 1px 6px rgba(0,0,0,.18); }
.page img { position:absolute; inset:0; width:100%; height:100%; display:block; transition:opacity .25s; }
.page img.hidden { opacity:0; }
#tip { position:fixed; pointer-events:none; z-index:10; background:var(--panel); color:var(--fg); border:1px solid var(--line);
  border-radius:6px; padding:6px 9px; font-size:13px; box-shadow:0 2px 8px rgba(0,0,0,.2); display:none; max-width:280px; }
#tip b { font-size:15px; }
.info { color:var(--muted); font-size:13px; }
.legend { display:flex; flex-wrap:wrap; gap:4px 10px; font-size:12px; color:var(--muted); padding:0 16px 8px; }
.legend span { display:inline-flex; align-items:center; gap:4px; } .legend i { width:11px; height:11px; border-radius:2px; display:inline-block; }
@media (max-width:640px) { header { gap:10px; } h1 { width:100%; } }
</style></head><body>
<header>
  <h1>Voynich pilot: glyph layer</h1>
  <div class="tabs" id="tabs"></div>
  <label class="switch"><input type="checkbox" id="scan" checked><span class="knob"></span><span>Scan</span></label>
  <div class="seg" id="mode"><button data-m="natural" class="on">Ink</button><button data-m="tinted">By letter family</button></div>
  <div class="seg" id="zoom"><button data-z="fit" class="on">Fit</button><button data-z="1">100%</button><button data-z="2">200%</button></div>
  <span class="info" id="info"></span>
</header>
<div class="legend" id="legend" hidden></div>
<div class="stage"><div class="page" id="page">
  <img id="i-scan" alt="scan"><img id="i-natural" alt="glyphs"><img id="i-tinted" class="hidden" alt="glyphs by family">
</div></div>
<div id="tip"></div>
<script>
const PAGES = __DATA__;
let cur = 0, mode = "natural", zoom = "fit";
const $ = id => document.getElementById(id);
function show(i) {
  cur = i; const p = PAGES[i];
  document.querySelectorAll("#tabs button").forEach((b, k) => b.classList.toggle("on", k === i));
  $("i-scan").src = p.scan; $("i-natural").src = p.natural; $("i-tinted").src = p.tinted;
  $("info").textContent = p.n_units + " glyph units (" + Object.entries(p.readers).filter(e => e[1]).map(e => e[0] + " " + e[1]).join(", ") + ")";
  $("legend").innerHTML = p.legend.map(l => `<span><i style="background:${l[1]}"></i>${l[0]}</span>`).join("");
  layout();
}
function layout() {
  const p = PAGES[cur], el = $("page");
  let w = zoom === "fit" ? Math.min(p.w, $("page").parentElement.clientWidth - 32) : p.w * Number(zoom);
  el.style.width = w + "px"; el.style.height = (w * p.h / p.w) + "px";
}
PAGES.forEach((p, i) => { const b = document.createElement("button"); b.textContent = p.folio; b.onclick = () => show(i); $("tabs").appendChild(b); });
$("scan").onchange = e => $("i-scan").classList.toggle("hidden", !e.target.checked);
document.querySelectorAll("#mode button").forEach(b => b.onclick = () => {
  mode = b.dataset.m; document.querySelectorAll("#mode button").forEach(x => x.classList.toggle("on", x === b));
  $("i-natural").classList.toggle("hidden", mode !== "natural"); $("i-tinted").classList.toggle("hidden", mode !== "tinted");
  $("legend").hidden = mode !== "tinted";
});
document.querySelectorAll("#zoom button").forEach(b => b.onclick = () => {
  zoom = b.dataset.z; document.querySelectorAll("#zoom button").forEach(x => x.classList.toggle("on", x === b)); layout();
});
window.addEventListener("resize", () => { if (zoom === "fit") layout(); });
$("page").addEventListener("mousemove", e => {
  const p = PAGES[cur], r = $("page").getBoundingClientRect(), k = p.w / r.width;
  const x = (e.clientX - r.left) * k, y = (e.clientY - r.top) * k;
  let hit = null, best = Infinity;
  for (const u of p.units) {
    if (x >= u[0] && x <= u[2] && y >= u[1] && y <= u[3]) { const a = (u[2] - u[0]) * (u[3] - u[1]); if (a < best) { best = a; hit = u; } }
  }
  const tip = $("tip");
  if (!hit) { tip.style.display = "none"; return; }
  if (hit[6] === "recovered") { tip.innerHTML = `<b>recovered writing</b><br><span class="info">found by the coverage check, confirmed by the model; not segmented into glyphs</span>`; tip.style.display = "block"; tip.style.left = (e.clientX + 14) + "px"; tip.style.top = (e.clientY + 14) + "px"; return; }
  tip.innerHTML = `<b>${hit[5]}</b> &nbsp;<span class="info">STA ${hit[4] || "-"} · ${hit[6]}</span><br>word: ${hit[7] || "-"}<br><span class="info">${hit[8]}</span>`;
  tip.style.display = "block"; tip.style.left = (e.clientX + 14) + "px"; tip.style.top = (e.clientY + 14) + "px";
});
$("page").addEventListener("mouseleave", () => $("tip").style.display = "none");
show(0);
</script></body></html>
"""


def build(cfg: Config):
    vc = cfg.data["viewer"]
    units = pq.read_table(cfg.path_of("glyphs") / "units.parquet").to_pylist()
    words = {w["word_id"]: w for w in pq.read_table(cfg.path_of("words") / "words.parquet").to_pylist()}
    eva = sta_to_eva(cfg)
    pages = []
    for folio in vc["pages"]:
        pu = [u for u in units if u["folio"] == folio and u["method"] in vc["reader_preference"]]
        pages.append(page_layers(cfg, folio, pu, words, eva))
        log.info("%s: %d glyph units", folio, pages[-1]["n_units"])
    out = cfg.path_of("qa") / "viewer" / vc["file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(HTML.replace("__DATA__", json.dumps(pages)), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="pipeline config (paths, layer outputs)")
    ap.add_argument("--viewer", required=True, help="viewer settings (configs/viewer.yaml)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stderr)])
    import yaml

    cfg = Config.load(args.config)
    with open(args.viewer, encoding="utf-8") as fh:
        settings = yaml.safe_load(fh)["viewer"]
    if "reviewed" in settings:
        from voynich_glyphs.viewer.reviewed import build_reviewed
        out = build_reviewed(cfg, settings)
    else:
        cfg.data["viewer"] = settings
        out = build(cfg)
    logging.info("viewer: %s (%.1f MB)", out, out.stat().st_size / 1e6)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
