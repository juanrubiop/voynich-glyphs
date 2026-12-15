#!/usr/bin/env bash
# Restore the exact L1 writing-mask input using the historical L9 code, inputs and the listed cached answers.
# With no argument, verify or populate the refit build's inputs directory.
set -euo pipefail
cd "$(dirname "$0")/.."
checkout=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
py=${PYTHON:-$checkout/.venv/bin/python}
settings=$(PYTHONPATH="$PWD/src" "$py" - <<'PY'
from pathlib import Path
import yaml
from voynich_glyphs.config import Config
refit = Config.load("configs/manuscript_refit.yaml")
replay = yaml.safe_load(Path("configs/manuscript_refit_snapshot.yaml").read_text())
build = Config.load("configs/manuscript_v3.yaml")["build"]
pin = refit["registration"]["boxes"]["writing_mask"]["sha256"]
print(pin, refit.path_of("processed") / "inputs" / pin / "candidates.parquet",
      replay["revision"], replay["answers"]["path"], replay["answers"]["sha256"],
      build["heavy_lock"], build["min_available_gib"],
      build["memory_poll_seconds"], sep="\n")
PY
)
{
    read -r pin
    read -r default_output
    read -r revision
    read -r answers
    read -r answers_sha
    read -r lock
    read -r min_memory
    read -r poll_seconds
} <<< "$settings"
output=${1:-$default_output}
check() { printf '%s  %s\n' "$pin" "$1" | sha256sum --check; }
if [[ -e "$output" ]]; then check "$output"; exit; fi
printf '%s  %s\n' "$answers_sha" "$answers" | sha256sum --check --quiet

# Stage on the destination filesystem so the verified table can be linked into place atomically.
mkdir -p "$(dirname "$output")"
work=$(mktemp -d "$(dirname "$output")/.refit-replay.XXXXXX")
work=$(realpath "$work")
trap 'rm -rf -- "$work"' EXIT
git archive "$revision" src configs schemas | tar -x -C "$work"
data_dir=$(realpath data)
archive="$work/data/processed/manuscript"
cache="$work/data/interim/llm_cache"
mkdir -p "$archive" "$cache"
ln -s "$data_dir/raw" "$work/data/raw"
for layer in l0 l2 l3 l5; do ln -s "$data_dir/processed/manuscript/$layer" "$archive/$layer"; done
# Copy exactly the answers the original run had cached; a missing one stops the restore here.
answer_paths() { awk '{print substr($1, 1, 2) "/" $1 ".json"}' "$answers"; }
answer_paths | rsync -r --files-from=- "$data_dir/interim/llm_cache/" "$cache/"
(
    flock -x 9
    until LC_ALL=C free -g | awk -v need="$min_memory" '/^Mem:/ {exit !($7 >= need)}'; do sleep "$poll_seconds"; done
    cd "$work"
    env -u OPENAI_API_KEY PYTHONPATH="$work/src" "$py" -m voynich_glyphs.coverage \
        --config configs/manuscript.yaml --coverage configs/coverage.yaml --cache-only
) 9>>"$checkout/$lock"
result="$archive/l9/candidates.parquet"
check "$result"
if [[ -n "${VOYNICH_ANSWER_LOG:-}" ]]; then
    # The replay runs the historical code, which has no answer log: record the listed answers it read.
    answer_paths | sed "s|^|$data_dir/interim/llm_cache/|" >> "$VOYNICH_ANSWER_LOG"
fi
ln "$result" "$output" || check "$output"
