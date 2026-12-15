#!/usr/bin/env bash
# L10 on the pages a running whole-manuscript L9 run has finished, without waiting for it:
#   1. the images the run has finished (every image it has started except the last), from its log;
#   2. L9 again on those pages from the call cache only (no model calls, no API key) into l9_partial;
#   3. L10 with that table.
# Usage: scripts/recover_partial.sh <l9 log> [pipeline config]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=${1:?L9 log of the running run}
C=${2:-configs/manuscript.yaml}
PAGES=$("$PY" - "$LOG" "$C" <<'EOF'
import re, sys
from voynich_glyphs.config import Config
log, conf = sys.argv[1], sys.argv[2]
cfg = Config.load(conf)
started = [m.group(1) for line in open(log) if (m := re.search(r"run: (\S+): body", line))]
done = {cfg.page(f)["s1_image_id"] for f in started[:-1]}
print(",".join(p["folio"] for p in cfg["pilot"] if p["s1_image_id"] in done))
EOF
)
echo "pages finished by L9: $(tr ',' '\n' <<<"$PAGES" | wc -l)"
env -u OPENAI_API_KEY "$PY" -m voynich_glyphs.coverage --config "$C" --coverage configs/coverage.yaml \
  --pages "$PAGES" --name partial --cache-only
"$PY" -m voynich_glyphs.recover --config "$C" --recover configs/recover.yaml --l9-name partial
