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
  *) echo "Use base, collect ID, smoke ID, train ID or merge SUITE" >&2; exit 2 ;;
esac
