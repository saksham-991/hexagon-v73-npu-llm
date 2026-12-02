#!/system/bin/sh
# Start the chat UI listener. Works as root or as a normal Termux user.
DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$DIR" || exit 1
export MODELS_DIR="${MODELS_DIR:-$DIR/models}"
export DROP_MODELS_DIR="${DROP_MODELS_DIR:-/sdcard/npu-models}"
export LLAMA_BASE="${LLAMA_BASE:-http://127.0.0.1:8090}"
export APP_PORT="${APP_PORT:-8080}"
export CTX_SIZE="${CTX_SIZE:-8192}"
export IDLE_TIMEOUT="${IDLE_TIMEOUT:-90}"
exec /data/data/com.termux/files/usr/bin/python3 "$DIR/app/server.py"
