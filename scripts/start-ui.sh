#!/system/bin/sh
cd /data/local/tmp/qwen-npu || exit 1
export LLAMA_BASE="${LLAMA_BASE:-http://127.0.0.1:8090}"
export APP_PORT="${APP_PORT:-8088}"
export CTX_SIZE="${CTX_SIZE:-8192}"
export IDLE_TIMEOUT="${IDLE_TIMEOUT:-90}"
exec /data/data/com.termux/files/usr/bin/python3 /data/local/tmp/qwen-npu/app/server.py
