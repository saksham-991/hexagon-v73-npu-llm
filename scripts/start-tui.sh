#!/data/data/com.termux/files/usr/bin/bash
# Terminal UI (Claude-Code-style) for the local NPU models.
# Requires: pip install textual rich
export NPU_BASE="${NPU_BASE:-http://127.0.0.1:8090}"
export NPU_MODELS_DIR="${NPU_MODELS_DIR:-/data/local/tmp/qwen-npu/models}"
cd "$(dirname "$0")/.."
exec python3 tui/npu_tui.py "$@"
