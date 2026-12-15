#!/usr/bin/env bash
# Build cut refinements on v3, then judge only changed free masks.
set -euo pipefail
cd "$(dirname "$0")/.."
checkout=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
py=${PYTHON:-$checkout/.venv/bin/python}
cfg=configs/manuscript_v3_quality.yaml
export PYTHONPATH="$PWD/src"
unset OPENAI_API_KEY
readarray -t memory < <("$py" -c '
import sys
from voynich_glyphs.config import Config
build = Config.load(sys.argv[1])["build"]
print(build["heavy_lock"], build["min_available_gib"], build["memory_poll_seconds"], sep="\n")
' "$cfg")

heavy() (
    flock -x 9
    until LC_ALL=C free -g | awk -v need="${memory[1]}" '/^Mem:/ { print; exit !($7 >= need) }'; do
        sleep "${memory[2]}"
    done
    "$@"
) 9>>"$checkout/${memory[0]}"

case "${1:-all}" in
    build|all)
        heavy "$py" -m scripts.build_cut_quality --config "$cfg"
        "$py" -m scripts.audit_cut_quality --config "$cfg"
        # Paired before/after sheets cited in qa/notes/cut-quality-2026-12-13.md (pinned as v4 evidence).
        "$py" -m scripts.inspect_ring_cuts --config "$cfg" --layer l5
        "$py" -m scripts.inspect_ring_cuts --config "$cfg" --layer l10_reviewed
        "$py" -m scripts.free_cut_sheets --config "$cfg" \
            444ab1da94ef0e21 ad886c9635ba5631 57780a9e9b3022b4 eae808ea648f55db \
            23d38306f04bb1da 10ef43e39876d1eb 80d55e9bbadfecd9 f4845e375cb9bb1e
        ;;
    votes) ;;
    *) echo "Usage: $0 [all|build|votes]" >&2; exit 2 ;;
esac
if [[ ${1:-all} != build ]]; then
    "$py" -m voynich_glyphs.labels.delta --config "$cfg" --baseline configs/manuscript_v3.yaml
    "$py" -m voynich_glyphs.labels.delta --config "$cfg" --baseline configs/manuscript_v3.yaml --unreviewed
    "$py" -m scripts.compare_l10 --config "$cfg" --comparison configs/comparison_l10.yaml
fi
