#!/system/bin/sh
# Start the 360M embedding classifier on HTP0 for the blob router.
# It stays resident beside the expert blob (~220 MB) and is pinned off cpu7.
D="$(cd "$(dirname "$0")/.." && pwd)"
PORT=8091

if command -v curl >/dev/null 2>&1 && \
   curl -fsS -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  exit 0
fi

export LD_LIBRARY_PATH="$D/lib:/vendor/lib64"
export ADSP_LIBRARY_PATH="$D/classifier"
export GGML_HEXAGON_FA_SELECT=1
export GGML_HEXAGON_OPPOLL=0
export GGML_HEXAGON_OPQUEUE=32
export GGML_HEXAGON_POWER_MODE=burst

MODEL="$D/classifier/SmolLM2-360M-Q4_0.gguf"
[ -f "$MODEL" ] || MODEL="$D/classifier/SmolLM2-135M-Q4_0.gguf"
[ -f "$MODEL" ] || exit 0

setsid /data/data/com.termux/files/usr/bin/taskset -c 0-7 \
  "$D/bin/llama-server" \
  -m "$MODEL" --device HTP0 -ngl 99 -t 2 -fa on \
  -c 512 --embedding --pooling last \
  --host 127.0.0.1 --port "$PORT" --no-webui \
  >>"$D/classifier/embed.log" 2>&1 </dev/null &
