"""Compose numbered batches and tally independent repeat votes."""

from __future__ import annotations

import io
import logging
import random
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from PIL import Image, ImageDraw, ImageFont, ImageOps

log = logging.getLogger(__name__)

FREE_CHOICES = ("not_a_glyph", "several_glyphs", "unsure")
ATTACHMENT_CHOICES = ("word_ink", "drawing", "folio_number", "other", "unsure")


def mix_plants(free, plants, size, seed):
    """Distribute blind controls across real queries, shuffling positions within each batch."""
    if size < 2:
        raise ValueError("A mixed query batch needs at least two slots")
    rng = random.Random(seed)
    plants = list(plants)
    rng.shuffle(plants)
    # The cumulative plant fraction changes by less than one position at each step.
    rows = []
    total = len(free) + len(plants)
    fi = pi = 0
    for i in range(1, total + 1):
        if i * len(plants) // total > pi:
            rows.append(plants[pi])
            pi += 1
        else:
            rows.append(free[fi])
            fi += 1
        if len(rows) == size or i == total:
            rng.shuffle(rows)
            yield rows
            rows = []


def panel(images, options, is_unit, reference=None):
    """Encode the exact numbered S1 panels sent to the judge and hashed by its cache."""
    prefix = "unit" if is_unit else "attachment"
    w = options[f"{prefix}_cell_width_px"]
    h = options[f"{prefix}_cell_height_px"]
    fs = options["label_px"]
    font = ImageFont.load_default(size=fs)
    cols = min(options["columns"], len(images))
    lines = (len(images) + cols - 1) // cols
    top = reference.height if reference is not None else 0
    width = max(cols * w, reference.width if reference is not None else 0)
    out = Image.new("RGB", (width, top + lines * (h + fs)), "white")
    if reference is not None:
        out.paste(reference, ((width - reference.width) // 2, 0))
    draw = ImageDraw.Draw(out)
    for i, crop in enumerate(images):
        x = i % cols * w + (width - cols * w) // 2
        y = top + i // cols * (h + fs)
        draw.text((x, y), f"Q{i + 1}", font=font, fill="black", anchor="lt")
        thumb = ImageOps.contain(crop, (w, h), Image.Resampling.LANCZOS)
        out.paste(thumb, (x + (w - thumb.width) // 2, y + fs + (h - thumb.height) // 2))
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=options["jpeg_quality"])
    return buf.getvalue()


def response_schema(n, choices):
    """Required, distinct query IDs prevent duplicate/missing slots or order-dependent guesses."""
    props = {f"Q{i + 1}": {"type": "string", "enum": list(choices)} for i in range(n)}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def majority(votes, repeats):
    """Require a strict majority of all scheduled repeats."""
    if not votes:
        return "no_answer"
    best, count = Counter(votes).most_common(1)[0]
    return best if count * 2 > repeats else "no_majority"


def attachment_decision(votes, repeats):
    """Vote on belonging to the word even when two rejection reasons differ."""
    decisions = ["keep" if v == "word_ink" else "reject"
                 for v in votes if v in ("word_ink", "drawing", "folio_number", "other")]
    decision = majority(decisions, repeats)
    return decision if decision in ("keep", "reject") else "review"


def judge_batches(judge, batches, lc):
    """Yield (kind, rows, repeat, call). Bound both active calls and rendered image memory."""
    model = lc["model"]
    workers, repeats = model["max_workers"], model["repeats"]
    if not 1 <= workers <= 8 or repeats < 1:
        raise ValueError("L11 needs 1–8 workers and at least one repeat")

    def jobs():
        for kind, rows, image, choices in batches:
            schema = response_schema(len(rows), choices)
            for repeat in range(repeats):
                yield kind, rows, repeat, (lc["prompts"][kind], image, schema, repeat, 0.0)

    def ask(args):
        schema = args[2]
        for _ in range(model["max_retries"] + 1):
            call = judge.ask(*args)
            if judge.dry_run and call["error"] == "dry_run":
                return call
            answer = call["parsed"] or {}
            if (not call["error"] and isinstance(answer, dict) and set(answer) == set(schema["required"])
                    and all(answer[k] in s["enum"] for k, s in schema["properties"].items())):
                return call
            if not call["error"]:
                raise ValueError(f"Invalid cached answer for {call['key']}. Check its schema before resuming.")
        raise RuntimeError(f"Judge failed for {call['key']}: {call['error']}")

    pending = {}
    stream = iter(jobs())
    # Check the backend on one real repeat before starting a full pool.
    first = next(stream, None)
    if first is None:
        return
    yield *first[:3], ask(first[3])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            while True:
                while len(pending) < workers and (job := next(stream, None)) is not None:
                    pending[pool.submit(ask, job[3])] = job[:3]
                if not pending:
                    return
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    yield *pending.pop(future), future.result()
        finally:
            for future in pending:
                future.cancel()
