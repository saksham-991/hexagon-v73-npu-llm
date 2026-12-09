#!/system/bin/sh
# Start the chat UI listener. Works as root or as a normal Termux user.
DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$DIR" || exit 1
export MODELS_DIR="${MODELS_DIR:-$DIR/models}"
export DROP_MODELS_DIR="${DROP_MODELS_DIR:-/sdcard/npu-models}"
export LLAMA_BASE="${LLAMA_BASE:-http://127.0.0.1:8090}"
export APP_PORT="${APP_PORT:-8080}"  # must match README/server.py/Android app
export CTX_SIZE="${CTX_SIZE:-16384}"
export IDLE_TIMEOUT="${IDLE_TIMEOUT:-90}"

# Idempotent: safe to paste the README start block twice (e.g. after a reboot
# when a listener from the previous session is still alive).
if command -v curl >/dev/null 2>&1 && \
   curl -fsS -m 2 "http://127.0.0.1:${APP_PORT}/api/health" >/dev/null 2>&1; then
  echo "UI already running on http://127.0.0.1:${APP_PORT} — nothing to do"
  exit 0
fi

# Start the 360M HTP0 embedding classifier used by the sticky blob router.
"$DIR/scripts/start-classifier.sh" 2>/dev/null || true

exec /data/data/com.termux/files/usr/bin/python3 "$DIR/app/server.py"
