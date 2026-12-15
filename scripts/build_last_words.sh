#!/usr/bin/env bash
# Replay the audit and append reviewed S1 hypotheses to the pinned v3 snapshot.
set -euo pipefail
cd "$(dirname "$0")/.."
checkout=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
py=${PYTHON:-$checkout/.venv/bin/python}
cfg=configs/manuscript_v3_last.yaml
export PYTHONPATH="$PWD/src"
unset OPENAI_API_KEY

out=$("$py" -c 'from voynich_glyphs.config import Config; import sys; print(Config.load(sys.argv[1]).path_of("processed"))' "$cfg")
mkdir -p "$out"
exec 8>>"$out/.build.lock"
flock -x 8

readarray -t memory < <("$py" -c '
from voynich_glyphs.config import Config
import sys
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

"$py" -c 'from scripts.compare_last_words import validated_source; from voynich_glyphs.config import Config; import sys; validated_source(Config.load(sys.argv[1]))' "$cfg"
"$py" -m scripts.last_word_audit --config "$cfg"
heavy "$py" -m voynich_glyphs.last_word_cuts --config "$cfg"
"$py" -m scripts.last_word_cut_gallery --config "$cfg" "$out/cuts"
heavy "$py" -m voynich_glyphs.last_word_placement --config "$cfg" "$@"
heavy "$py" -m scripts.last_word_paint --config "$cfg"
heavy "$py" -m scripts.last_word_located --config "$cfg"
heavy "$py" -m scripts.compare_l10 --config "$cfg" --last-words
