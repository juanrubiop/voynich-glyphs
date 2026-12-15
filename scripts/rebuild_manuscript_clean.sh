#!/usr/bin/env bash
# Independent whole-manuscript rebuild from a clean clone of the committed repository, v1 to v4.
# Model answers come only from the saved call caches (a stand-in `codex` refuses every call, the API key is
# unset); raw inputs are linked read-only. Ends with a byte comparison of every table against this checkout.
#   REBUILD_DEST=/path bash scripts/rebuild_manuscript_clean.sh [FIRST_STAGE]
#   ANSWERS_BUNDLE=/path/answers-bundle-v4.tar.gz ...   use only the answers bundle instead of the full caches
set -euo pipefail
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
DEST="${REBUILD_DEST:-$REPO/../voynich-rebuild}"
export REPO PYTHON=$REPO/.venv/bin/python PY=$REPO/.venv/bin/python
stages=(setup v1 refit modelboxes v2 v2_l9 fill v3 last quality v4 compare)
first=${1:-setup}
step() { echo "=== $(date '+%H:%M:%S') $*"; }

setup() {
  rm -rf "$DEST"; git clone --quiet "$REPO" "$DEST"; cd "$DEST"
  mkdir -p data/interim data/processed scratch .bin
  ln -s "$REPO/data/raw" data/raw
  cp -a "$REPO/data/interim/l0" "$REPO/data/interim/l0_manuscript" "$REPO/data/interim/manuscript" data/interim/
  if [[ -n "${ANSWERS_BUNDLE:-}" ]]; then
    # only the answers the build reads and the pinned review images (scripts/answers_bundle.py)
    tar -xzf "$ANSWERS_BUNDLE" -C .
    sha256sum --quiet -c <(tail -n +2 ANSWERS.tsv | awk -F'\t' '{print $3"  "$1}')
  else
    cp -a "$REPO/data/interim/llm_cache" "$REPO/data/interim/refit_replay_answers.txt" data/interim/
    for c in manuscript_v3/label_cache manuscript_v4/label_cache manuscript_v3_quality/label_cache \
             manuscript_v3_last/placement/cache manuscript_v2_fill/model_fill/cache manuscript_v2/l11_reviewed/cache; do
      mkdir -p "data/processed/$(dirname $c)"; cp -a "$REPO/data/processed/$c" "data/processed/$c"
    done
    # review evidence captured by hand (pinned by sha256 in configs/last_word_audit_reviews.yaml)
    grep -oE "source: data/[^ ]+" configs/last_word_audit_reviews.yaml | cut -d" " -f2 | sort -u | while read -r f; do
      mkdir -p "$(dirname "$f")"; cp -a "$REPO/$f" "$f"; done
  fi
  printf '#!/bin/sh\necho "clean rebuild: model call refused (cache miss)" >&2\nexit 3\n' > .bin/codex; chmod +x .bin/codex
  git log --oneline -1
}

for s in "${stages[@]}"; do
  if [[ -n "$first" && "$s" != "$first" ]]; then continue; fi
  first=
  step "$s"
  if [[ $s == setup ]]; then setup; continue; fi
  cd "$DEST"
  export PATH="$DEST/.bin:/usr/local/bin:/usr/bin:/bin" PYTHONPATH="$DEST/src"
  unset OPENAI_API_KEY OPENAI_ADMIN_KEY
  case $s in
    v1)
      $PY -m voynich_glyphs.sources --config configs/manuscript.yaml --manifest-only
      for l in ivtff registration words ink strokes glyphs; do step "v1 $l"; $PY -m voynich_glyphs.$l --config configs/manuscript.yaml; done ;;
    refit)
      bash scripts/restore_refit_snapshot.sh
      $PY -m voynich_glyphs.registration --config configs/manuscript_refit.yaml ;;
    modelboxes)
      $PY -m voynich_glyphs.registration.model_boxes --config configs/manuscript_modelboxes.yaml \
          --folios f9r f71v f76v fRos f86v4 f89r2 f90v2 f101v f116v
      $PY -m voynich_glyphs.registration.model_boxes --config configs/manuscript_modelboxes_f101v_left.yaml --folios f101v ;;
    v2) bash scripts/build_manuscript_v2.sh ;;
    v2_l9)
      $PY -m voynich_glyphs.coverage --config configs/manuscript_v2.yaml --coverage configs/coverage_v2.yaml
      mkdir -p data/processed/manuscript_v2/comparison
      cp qa/manuscript_v2/comparison/*.csv data/processed/manuscript_v2/comparison/ ;;
    fill) bash scripts/prepare_manuscript_v2_fill.sh; bash scripts/build_manuscript_v2_fill.sh ;;
    v3) bash scripts/build_manuscript_v3.sh ;;
    last) bash scripts/build_last_words.sh --cache-only ;;
    quality) bash scripts/build_cut_quality.sh ;;
    v4) bash scripts/build_manuscript_v4.sh --cache-only ;;
    compare)
      $PY - <<'EOF'
import hashlib, os, pathlib
A = pathlib.Path(os.environ["REPO"]) / "data/processed"; B = pathlib.Path("data/processed")
def h(p): return hashlib.sha256(p.read_bytes()).hexdigest()
for build in ["manuscript", "manuscript_refit", "manuscript_modelboxes", "manuscript_v2", "manuscript_v2_fill",
              "manuscript_v3", "manuscript_v3_last", "manuscript_v3_quality", "manuscript_v4"]:
    same = diff = missing = 0; bad = []
    for f in sorted((B / build).rglob("*.parquet")):
        if any(part.startswith(".") for part in f.relative_to(B).parts):  # generations behind stable links
            continue
        o = A / f.relative_to(B)
        if not o.exists(): missing += 1; continue
        if h(f) == h(o): same += 1
        else: diff += 1; bad.append(str(f.relative_to(B)))
    print(f"{build}: {same} identical, {diff} differ, {missing} new-only", bad[:6])
rel = "manuscript_v4/release"
pa = sorted(p.relative_to(A / rel) for p in (A / rel).rglob("*") if p.is_file())
pb = sorted(p.relative_to(B / rel) for p in (B / rel).rglob("*") if p.is_file())
same = sum(h(A / rel / p) == h(B / rel / p) for p in pa if p in set(pb))
print(f"release package: {same} of {len(pa)} files identical ({len(pb)} in the rebuild)")
EOF
      ;;
  esac
done
step done
