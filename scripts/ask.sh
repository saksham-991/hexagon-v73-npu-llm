#!/system/bin/sh
# One-shot question to the NPU model. Works as root or as a normal Termux user.
DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$DIR" || exit 1
export LD_LIBRARY_PATH="$DIR/lib:/vendor/lib64"
export ADSP_LIBRARY_PATH="$DIR/lib"
# HMX is enabled by leaving GGML_HEXAGON_MM_SELECT unset (build b12905+).
# FA_SELECT=1 + -fa on is the corrected, fast attention path on v73.
export GGML_HEXAGON_FA_SELECT="${GGML_HEXAGON_FA_SELECT:-1}"
export GGML_HEXAGON_OPPOLL="${GGML_HEXAGON_OPPOLL:-1}"
export GGML_HEXAGON_OPQUEUE="${GGML_HEXAGON_OPQUEUE:-32}"
export GGML_HEXAGON_POWER_MODE="${GGML_HEXAGON_POWER_MODE:-burst}"
MODEL="${MODEL:-$DIR/models/Qwen3-1.7B-Q4_0.gguf}"
exec ./bin/llama-cli -m "$MODEL" --device HTP0 -ngl 99 -t 4 -fa on -c 4096 -st -p "$1" -n "${2:-256}"
