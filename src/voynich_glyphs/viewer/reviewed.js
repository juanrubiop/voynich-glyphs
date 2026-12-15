// A separate script per folio keeps the viewer local-file compatible and bounds browser memory.
"use strict";
const el = id => document.getElementById(id);
const folios = CATALOG.folios;
const viewerTitle = "Voynich manuscript" + (CATALOG.version ? " " + CATALOG.version : "") + " · Glyph viewer";
document.querySelector("h1").textContent = viewerTitle;
const current = Math.max(0, folios.indexOf(new URLSearchParams(location.search).get("folio")));
const navigate = index => { location.search = new URLSearchParams({folio: folios[index]}); };
for (const folio of folios) el("folio").add(new Option(folio, folio));
el("folio").selectedIndex = current;
el("folio").onchange = e => navigate(e.target.selectedIndex);
el("prev").disabled = current === 0;
el("next").disabled = current === folios.length - 1;
el("prev").onclick = () => navigate(current - 1);
el("next").onclick = () => navigate(current + 1);

const script = document.createElement("script");
script.src = "pages/" + current + ".js";
script.onload = showPage;
script.onerror = () => { el("heading").textContent = "Could not load " + folios[current]; };
document.body.appendChild(script);

function colour(unit) {
  const colours = CATALOG.colours;
  if (unit.kind !== "word") return colours[unit.kind];
  return CATALOG.palette[unit.family] || colours.unlabelled;
}

function describe(u) {
  if (u.kind === "attached") return "Reviewed L10 attachment · " + u.pixels.toLocaleString() + " S1 pixels"
    + (u.word ? "\nRecipient word · " + u.word : "") + (u.line ? "\nLine · " + u.line : "");
  if (u.kind === "folio_number") return "L10 folio-number unit";
  if (u.kind === "free") {
    const verdict = u.suggestion
      ? "L11 suggestion · STA " + u.suggestion + (u.suggested_eva ? " · EVA " + u.suggested_eva : "")
      : "L11 review · " + u.verdict.replaceAll("_", " ") + " (no suggested STA label)";
    return "L10 free unit\n" + verdict;
  }
  const glyph = u.label ? u.method + " reading · STA " + u.label + (u.eva ? " · EVA " + u.eva : "")
    : u.method === "retained_word_ink" ? "L10 retained word ink" : "Unlabelled word component";
  return glyph + (u.word ? "\nWord · " + u.word : "") + (u.line ? "\nLine · " + u.line : "")
    + (u.recovered ? "\nRecovered ink · " + u.recovered.toLocaleString() + " S1 pixels" : "");
}

// The saved COCO runs are column-major in the tight S1 box. Draw each tile at its exact
// S1 position. A transparent corner of a rotated unit should not intercept a neighbouring glyph.
function contains(unit, x, y) {
  const [left, top, w, h] = unit.box;
  x = Math.floor(x) - left;
  y = Math.floor(y) - top;
  if (x < 0 || y < 0 || x >= w || y >= h) return false;
  const target = x * h + y;
  let end = 0;
  for (let i = 0; i < unit.runs.length; i++) {
    end += unit.runs[i];
    if (end > target) return i % 2 === 1;
  }
  return false;
}

function paint(ctx, tile, unit, rgb) {
  const [x, y, w, h] = unit.box;
  tile.width = w;
  tile.height = h;
  const tc = tile.getContext("2d");
  const pixels = tc.createImageData(w, h);
  let start = 0;
  for (let i = 0; i < unit.runs.length; i++) {
    const end = start + unit.runs[i];
    if (i % 2) {
      for (let p = start; p < end; p++) {
        const offset = (p % h * w + Math.floor(p / h)) * 4;
        pixels.data[offset] = rgb[0];
        pixels.data[offset + 1] = rgb[1];
        pixels.data[offset + 2] = rgb[2];
        pixels.data[offset + 3] = 255;
      }
    }
    start = end;
  }
  tc.putImageData(pixels, 0, 0);
  ctx.drawImage(tile, x, y);
}

function showPage() {
  const p = PAGE, scan = el("scan"), canvas = el("layer"), stage = el("stage");
  const tile = document.createElement("canvas");
  const choices = el("free");
  let pinned = null, visible = [];
  el("heading").textContent = p.folio;
  document.title = p.folio + " · " + viewerTitle;
  const free = p.units.filter(u => u.kind === "free");
  const numbers = p.units.filter(u => u.kind === "folio_number");
  const words = p.units.length - free.length - numbers.length;
  const recovered = p.units.filter(u => u.kind === "word" && u.recovered > 0).length;
  el("counts").textContent = words.toLocaleString() + " word units (" + recovered + " with recovered ink), "
    + free.length + " free units, " + numbers.length + " folio-number units.";
  p.units.forEach((u, i) => {
    if (u.kind !== "word") choices.add(new Option((choices.length) + " · "
      + (u.kind === "folio_number" ? "Folio number" : u.suggestion ? "Suggestion " + u.suggestion : "Free unit"), i));
  });
  choices.disabled = choices.length === 1;

  function inspect(unit) {
    const mark = el("focusBox");
    mark.hidden = !unit;
    el("details").textContent = unit ? describe(unit) : "";
    if (!unit) return;
    const [x, y, w, h] = unit.box;
    Object.assign(mark.style, {left: 100*x/p.width+"%", top: 100*y/p.height+"%",
                               width: 100*w/p.width+"%", height: 100*h/p.height+"%"});
  }

  function render() {
    const mode = el("mode").value;
    canvas.width = scan.naturalWidth;
    canvas.height = scan.naturalHeight;
    const ctx = canvas.getContext("2d");
    ctx.scale(canvas.width / p.width, canvas.height / p.height);
    visible = mode === "recovery" ? [...p.attached, ...free, ...numbers] : p.units;
    for (const u of visible) paint(ctx, tile, u, colour(u));
    el("scope").textContent = mode === "recovery"
      ? "Attached pixels include candidate ink already inside a word. The free units and folio numbers show their own masks."
      : "Each word shows the first available RF, ZL, GC or component segmentation, plus any retained fragments.";
    if (mode === "ink") {
      ctx.globalCompositeOperation = "source-in";
      ctx.drawImage(scan, 0, 0, p.width, p.height);
    }
    const legend = el("legend");
    legend.replaceChildren();
    function swatch(label, rgb) {
      const entry = document.createElement("span"), dot = document.createElement("i");
      dot.style.backgroundColor = "rgb(" + rgb.join(",") + ")";
      entry.append(dot, label);
      legend.append(entry);
    }
    if (mode !== "ink") {
      if (mode === "family") {
        for (const f of [...new Set(p.units.map(u => u.family).filter(Boolean))].sort()) swatch(f, CATALOG.palette[f]);
        if (p.units.some(u => u.kind === "word" && !u.family)) swatch("Unlabelled", CATALOG.colours.unlabelled);
      } else if (p.attached.length) swatch("Attached candidate ink", CATALOG.colours.attached);
      if (free.length) swatch("Free unit", CATALOG.colours.free);
      if (numbers.length) swatch("Folio number", CATALOG.colours.folio_number);
    }
  }

  function layout() {
    stage.style.width = el("zoom").checked ? scan.naturalWidth + "px" : "min(100%, " + scan.naturalWidth + "px)";
    stage.style.aspectRatio = p.width + " / " + p.height;
  }
  function hit(event) {
    const rect = stage.getBoundingClientRect();
    const x = (event.clientX - rect.left) * p.width / rect.width;
    const y = (event.clientY - rect.top) * p.height / rect.height;
    return visible.findLast(u => contains(u, x, y));
  }
  stage.onpointermove = event => { if (!pinned) inspect(hit(event)); };
  stage.onpointerleave = () => inspect(pinned);
  stage.onclick = event => {
    pinned = hit(event);
    choices.value = pinned && (pinned.kind === "free" || pinned.kind === "folio_number") ? String(p.units.indexOf(pinned)) : "";
    inspect(pinned);
  };
  choices.onchange = () => {
    pinned = choices.value !== "" ? p.units[Number(choices.value)] : null;
    inspect(pinned);
    if (pinned) el("focusBox").scrollIntoView({block: "nearest", inline: "nearest"});
  };
  el("showScan").onchange = e => { scan.hidden = !e.target.checked; };
  el("zoom").onchange = layout;
  el("mode").onchange = () => { pinned = null; choices.value = ""; inspect(null); render(); };
  scan.onload = () => { render(); layout(); };
  scan.onerror = () => { el("details").textContent = "Could not load the local S1 scan."; };
  scan.src = p.scan;
}
