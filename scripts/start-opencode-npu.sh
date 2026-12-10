#!/system/bin/sh
# Start the resident NPU proxy for OpenCode (idempotent).
# OpenCode provider "npu" -> http://127.0.0.1:8090/v1.
# The proxy keeps ONE llama-server resident on HTP0/HMX (pinned to CPU0,
# taskset, OPPOLL=1), prewarms it at startup, streams reasoning live, and
# unloads it after NPU_IDLE_TIMEOUT seconds idle (proxy.log has details).
DIR="$(cd "$(dirname "$0")/.." && pwd)"
if curl -fsS -m 2 http://127.0.0.1:8090/health >/dev/null 2>&1; then
  echo "npu proxy already running on :8090 — nothing to do"
  exit 0
fi
setsid nohup /data/data/com.termux/files/usr/bin/python3 "$DIR/scripts/npu-opencode-proxy.py" \
  >>"$DIR/proxy.log" 2>&1 </dev/null &
echo "npu proxy started (log: $DIR/proxy.log)"
