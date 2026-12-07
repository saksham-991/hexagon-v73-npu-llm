#!/data/data/com.termux/files/usr/bin/bash
# ai - launch the llama.cpp CLI on the Hexagon NPU with a named local model.
#
#   ai                 list available models
#   ai lfm-230m        open the 230M LFM
#   ai qwen-coder      open Qwen2.5-Coder-3B
#   ai <name> <args>   extra args are passed straight to llama-cli
#
# Env: AI_CTX (default 4096), AI_KV (f16|q8_0, default f16), AI_THREADS (6).
set -u
D=/data/data/com.termux/files/home/npu-runtime
M="$D/models"

declare -A MODELS=(
  [lfm-230m]="$D/draft/LFM2.5-230M-Q4_0.gguf"
  [lfm3-1.7b]="$M/LFM3-1.7B-Q4_0.gguf"
  [lfm3-prune12]="$M/LFM3-prune12-Q4_0.gguf"
  [qwen-coder]="$M/qwen2.5-coder-3b-instruct-q4_0.gguf"
  [qwen3-0.6b-instruct]="$M/qwen3-0.6b-instruct-Q4_0.gguf"
  [nemotron-3b]="$M/3B-Q4_0.gguf"
  [granite-3b-a800m]="$M/granite-3.1-3b-a800m-instruct-Q4_0.gguf"
  [vibe-moe]="$D/moe/dl1/vibe-moe-Q4_0.gguf"
  [vibe-moe-small]="$D/moe/dl2/vibe-moe-Q4_0.gguf"
  [qwen-moe]="$D/moe/qwen/qwen-moe-Q4_0.gguf"
)

if [ $# -eq 0 ] || [ "$1" = list ] || [ "$1" = -h ] || [ "$1" = --help ]; then
  echo "usage: ai <model> [llama-cli args...]"
  echo
  for k in "${!MODELS[@]}"; do
    f=${MODELS[$k]}
    if [ -f "$f" ]; then
      printf '  %-16s %8.0f MB  %s\n' "$k" "$(( $(stat -c%s "$f") / 1000000 ))" "${f#$D/}"
    fi
  done | sort
  exit 0
fi

name=$1; shift
model=${MODELS[$name]:-}
if [ -z "$model" ]; then
  # Accept a bare filename or a path, not only catalog names.
  for cand in "$name" "$name.gguf" "$M/$name" "$M/$name.gguf" "$D/draft/$name" \
              "$D/moe/$name" "$D/moe/dl1/$name" "$D/moe/dl2/$name" "$D/moe/qwen/$name"; do
    if [ -f "$cand" ]; then model="$cand"; break; fi
  done
  # fuzzy match a gguf in the current directory (ai qwen -> ./qwen3-...gguf)
  if [ -z "$model" ]; then
    model=$(find . -maxdepth 1 -iname "*${name}*.gguf" 2>/dev/null | head -1)
  fi
fi
if [ -z "$model" ]; then
  echo "ai: unknown model '$name' (try: ai list)" >&2
  exit 1
fi
[ -f "$model" ] || { echo "ai: missing file $model" >&2; exit 1; }

export LD_LIBRARY_PATH="$D/lib:/vendor/lib64"
export ADSP_LIBRARY_PATH="$D/lib"
export GGML_HEXAGON_FA_SELECT="${GGML_HEXAGON_FA_SELECT:-1}"
export GGML_HEXAGON_OPPOLL="${GGML_HEXAGON_OPPOLL:-0}"
export GGML_HEXAGON_OPQUEUE="${GGML_HEXAGON_OPQUEUE:-32}"
export GGML_HEXAGON_POWER_MODE="${GGML_HEXAGON_POWER_MODE:-burst}"

CTX="${AI_CTX:-4096}"
KV="${AI_KV:-f16}"
# Thinking ON by default (6a7c821). Override with
# AI_TEMPLATE_KWARGS='{"enable_thinking": false}' for terse answers.
TKW="${AI_TEMPLATE_KWARGS:-{\"enable_thinking\": true}}"
exec "$D/bin/llama-cli" -m "$model" --device HTP0 -ngl 99 \
  -t "${AI_THREADS:-6}" -tb "${AI_THREADS:-6}" -fa on -c "$CTX" -b 256 -ub 256 \
  --cache-type-k "$KV" --cache-type-v "$KV" --jinja --chat-template-kwargs "$TKW" "$@"
