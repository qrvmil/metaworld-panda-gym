#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
work=${A100_WORKDIR:-"$here/work"}

if [[ ${1:-} == "-h" || ${1:-} == "--help" ]]; then
    cat <<'HELP'
LIBERO-90 | pi0.5 | Linux, Python 3.11, one A100 80 GB, 100 GiB of disk

From the repository root, with the separate input archive supplied by the team:

    bash IJCAI/a100/run.sh setup /path/to/ijcai-a100-inputs.tar.gz
    bash IJCAI/a100/run.sh train
    bash IJCAI/a100/run.sh pack

Setup installs the dependencies, verifies all inputs and checks 85 demos on CPU.
Use CUDA_VISIBLE_DEVICES to select a free GPU unless set by your scheduler.
The sequential run takes about four hours. Each new task uses one demonstration
and 200 updates. The model is saved and reloaded every ten tasks and at the end.
Repeat train in the same workspace to resume. For a planned pause after 20
tasks, use train --stop-after 20. The final checkpoint is named after_21
because 21 is the last task ID. Return full85.tar and full85.tar.sha256.

Default workspace: IJCAI/a100/work. Set A100_WORKDIR before setup to use
another filesystem. The returned files are in the workspace under return/.
Repeat check to verify the inputs without a GPU. Evaluation runs separately.

Optional, only when requested: reset followed by pack-reset runs 11 independent
pairs of full and head adaptation from the same parent. Allow 145 GiB more
disk and return reset11.tar and reset11.tar.sha256. Keep all data, weights and
returned archives private. Checkpoints may contain absolute filesystem paths.
HELP
    exit 0
fi

unset PYTHONHOME PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$(dirname -- "$here")"

if [[ ${1:-} == setup ]]; then
    if [[ $# -ne 2 || ! -f $2 ]]; then
        echo "Use setup /path/to/ijcai-a100-inputs.tar.gz" >&2
        exit 2
    fi
    python3.11 --version
    expected=0e1c9e45caeb33dc358c74ead7def84f1640fea54da30e452cd1136ecd375209
    actual=$(sha256sum -- "$2")
    if [[ ${actual%% *} != "$expected" ]]; then
        echo "The input archive does not match the experiment." >&2
        exit 1
    fi
    mkdir -p -- "$work"
    if [[ ! -e "$work/data" && ! -e "$work/checkpoints" ]]; then
        unpack=$(mktemp -d -- "$work/.inputs.XXXXXXXX")
        tar -xzf "$2" -C "$unpack" --no-same-owner --strip-components=1
        mv -T -- "$unpack/checkpoints" "$work/checkpoints"
        mv -T -- "$unpack/data" "$work/data"
        rmdir -- "$unpack"
    fi
    if [[ ! -x "$work/.venv/bin/python" ]]; then
        python3.11 -m venv "$work/.venv"
    fi
    "$work/.venv/bin/python" -m pip install -r "$here/requirements.txt"
    "$work/.venv/bin/python" -m pip check
    set -- check
fi

if [[ ! -d "$work/checkpoints" || ! -d "$work/data" ]]; then
    echo "Missing inputs. Run bash IJCAI/a100/run.sh --help for setup instructions." >&2
    exit 2
fi
cd -- "$work"
python_bin=${PYTHON:-"$PWD/.venv/bin/python"}
if [[ ! -x "$python_bin" ]]; then
    echo "Python environment missing. Run setup or set PYTHON to the interpreter path." >&2
    exit 2
fi
exec "$python_bin" "$here/handoff.py" "$@"
