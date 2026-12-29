#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export W="${W:-$PWD/runs}"
[[ "$W" = /* ]] || { echo "Use an absolute W path" >&2; exit 1; }
: "${UV:=uv}"
export UV_CACHE_DIR="$W/uv-cache" UV_LINK_MODE=copy VIRTUAL_ENV="$W/env"
mkdir -p "$W"/{logs,base/checkpoints,data}
if [ ! -d author ]; then
  git clone https://github.com/MergeVLA/MergeVLA.git author
  git -C author checkout --detach 5ef0e0d09af166d6e6c7128e0189cc0c5896737c
fi
test "$(git -C author rev-parse HEAD)" = 5ef0e0d09af166d6e6c7128e0189cc0c5896737c
if ! [ -x "$VIRTUAL_ENV/bin/python" ]; then "$UV" venv --python 3.11 "$VIRTUAL_ENV"; fi
(
cd "$W/base"
file=checkpoints/step-020792-epoch-01-loss=0.5268.pt
curl -fsSL --retry 3 'https://huggingface.co/Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b/resolve/5cfd2cc6da00c06e0be7abf35d43ec792d8e9498/config.json' -o config.json
if ! [ -f "$file" ]; then
  curl -fsSL --retry 4 -C - "https://huggingface.co/Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b/resolve/5cfd2cc6da00c06e0be7abf35d43ec792d8e9498/$file" -o "$file.part"
  echo "d86525b8d21865b2e83d4a403ee9d1b641579bb41259111d7e3cc7f7ed46564a  $file.part" | sha256sum -c -
  mv "$file.part" "$file"
fi
) > "$W/logs/base" 2>&1 &
base_pid=$!

if ! [ -d dlimp ]; then
  git clone https://github.com/moojink/dlimp_openvla.git dlimp
  git -C dlimp checkout --detach 040105d256bd28866cc6620621a3d5f7b6b91b46
fi
test "$(git -C dlimp rev-parse HEAD)" = 040105d256bd28866cc6620621a3d5f7b6b91b46
"$UV" pip install --no-deps -r requirements.lock
"$UV" pip freeze > "$W/logs/requirements.lock"
"$VIRTUAL_ENV/bin/python" -u prepare_auxiliary_assets.py --cache-dir "$W/hf" --receipt "$W/aux.json" > "$W/logs/aux" 2>&1
wait "$base_pid"
echo SETUP_OK
