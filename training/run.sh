#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
[[ "$W" = /* && -x "$W/env/bin/python" ]] || { echo "Run setup.sh first and use an absolute W path" >&2; exit 1; }
export SLURM_JOB_ID="${SLURM_JOB_ID:-local-$$}"
case "${1:-}" in
  base) exec python -u model.py ;;
  collect|smoke|train)
    [[ "${2:-}" =~ ^[0-9]$ ]] || { echo "Expected task ID 0-9" >&2; exit 2; }
    export SLURM_ARRAY_TASK_ID="$2"
    case "$1" in
      collect) exec python -u collect.py ;;
      smoke) exec python -u train.py --smoke ;;
      train)
        suite=mw
        if (( $2 >= 5 )); then suite=panda; fi
        if [[ -e "$W/training/$suite/$(($2 % 5))/final.pt" ]]; then echo "Already trained" >&2; exit 1; fi
        exec python -u train.py ;;
    esac ;;
  merge)
    [[ "${2:-}" =~ ^(mw|panda)$ ]] || { echo "Expected mw or panda" >&2; exit 2; }
    exec python -u combine.py "$2" ;;
  calibrate|eval)
    [[ "${2:-}" =~ ^(mw|panda)$ ]] || { echo "Expected mw or panda" >&2; exit 2; }
    suite=$2
    if [[ "$1" == calibrate ]]; then
      exec python -u rollouts.py "$suite" --calibrate-only
    fi
    for t in {0..4}; do
      idx=$t
      if [[ "$suite" == panda ]]; then idx=$((t+5)); fi
      SLURM_ARRAY_TASK_ID=$idx python -u controls.py
      if [[ "$suite" == panda ]]; then
        SLURM_ARRAY_TASK_ID=$t python -u check_reset.py
      fi
    done
    python -u rollouts.py "$suite"
    exec python -u report.py "$W" "$suite" ;;
  unseen)
    [[ "${2:-}" =~ ^[0-6]$ ]] || { echo "Expected unseen ID 0-6" >&2; exit 2; }
    export SLURM_ARRAY_TASK_ID="$2"
    if [[ "$2" == 6 && ! -f ../unseen_assets/colored_cube.png ]]; then
      mkdir -p ../unseen_assets
      texture=$(mktemp ../unseen_assets/texture.XXXXXXXX)
      curl -fsSL --retry 3 https://raw.githubusercontent.com/qgallouedec/panda-gym/v3.0.7/panda_gym/assets/colored_cube.png -o "$texture"
      echo "6d7a1dc3691f7a42b1b227b68f3d59dc66381f691e62e51fb296602135ba340b  $texture" | sha256sum -c -
      mv "$texture" ../unseen_assets/colored_cube.png
    fi
    if [[ ! -f "$W/unseen/controls/$2.json" ]]; then
      python -u unseen_controls.py
    fi
    if [[ "$2" != 6 && ! -f "$W/unseen/controls/privileged-$2.json" ]]; then
      python -u unseen_teacher.py
    fi
    exec python -u unseen_rollouts.py ;;
  report)
    case "${2:-}" in
      seen) exec python -u report.py "$W" ;;
      unseen) exec python -u unseen_report.py "$W/unseen" --complete ;;
      *) echo "Expected seen or unseen" >&2; exit 2 ;;
    esac ;;
  *) echo "Use base, collect/smoke/train ID, merge/calibrate/eval SUITE, unseen ID, report seen/unseen" >&2; exit 2 ;;
esac
