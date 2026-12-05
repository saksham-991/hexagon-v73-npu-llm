#!/data/data/com.termux/files/usr/bin/bash
# Install the full NPU chat stack WITHOUT root, into app-private storage.
# Run as the normal Termux user (do NOT use sudo/su):
#   bash scripts/install-noroot.sh
#
# Verified on Xiaomi Pad 7 (SM7675 / Hexagon v73); non-root Termux (u0_aNNN)
# loads libcdsprpc.so (a public vendor library) and reaches the unsigned cDSP
# protection domain directly. No su, no Magisk, no /data/local/tmp exec needed.
set -eu

LLAMA_BUILD="${LLAMA_BUILD:-b12905}"
DIR="${NPU_DIR:-$HOME/npu-runtime}"
MODEL_URL="${MODEL_URL:-https://huggingface.co/mohommed/LFM3-1.7B-Frontier-SmartAgent-GGUF/resolve/main/lfm3-1.7b-frontier-q8_0.gguf}"
MODEL_NAME="${MODEL_NAME:-lfm3-1.7b-frontier-q8_0.gguf}"
MIN_MODEL_BYTES=1500000000
PY=/data/data/com.termux/files/usr/bin/python3

log() { echo "[install-noroot] $*"; }

log "runtime directory: $DIR"
mkdir -p "$DIR/bin" "$DIR/lib" "$DIR/models" "$DIR/app/static" "$DIR/scripts"
# Shared-storage drop folder: any compatible GGUF copied here appears in the
# UI model picker. If Termux lacks storage permission, termux-setup-storage
# fixes it; the installer still succeeds without it.
mkdir -p /sdcard/npu-models 2>/dev/null || log "no /sdcard access yet (run termux-setup-storage if you want drop-in models)"

log "1/5 downloading llama.cpp $LLAMA_BUILD Snapdragon runtime (HMX-capable)"
TMP=$(mktemp -d "$DIR/.tmp.XXXXXX")
URL="https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_BUILD/llama-${LLAMA_BUILD}-bin-android-arm64-snapdragon.tar.gz"
curl -fL --retry 3 "$URL" -o "$TMP/runtime.tar.gz"
tar -xzf "$TMP/runtime.tar.gz" -C "$DIR" --strip-components=1
chmod 755 "$DIR/bin"/* 2>/dev/null || true
chmod 755 "$DIR/lib"/*.so 2>/dev/null || true
rm -rf "$TMP"
[ -x "$DIR/bin/llama-server" ] || { echo "[install-noroot] ERROR: llama-server missing" >&2; exit 1; }
[ -f "$DIR/lib/libggml-htp-v73.so" ] || { echo "[install-noroot] ERROR: v73 HTP kernel missing" >&2; exit 1; }

log "2/5 model: $MODEL_NAME (~1.05 GB)"
if [ -f "$DIR/models/$MODEL_NAME" ]; then
  size=$(stat -c %s "$DIR/models/$MODEL_NAME" 2>/dev/null || echo 0)
  if [ "$size" -lt "$MIN_MODEL_BYTES" ]; then
    log "existing file too small ($size), re-downloading"
    rm -f "$DIR/models/$MODEL_NAME"
  else
    log "already present ($size bytes)"
  fi
fi
if [ ! -f "$DIR/models/$MODEL_NAME" ]; then
  curl -fL --retry 3 -o "$DIR/models/$MODEL_NAME.tmp" "$MODEL_URL"
  mv "$DIR/models/$MODEL_NAME.tmp" "$DIR/models/$MODEL_NAME"
fi
printf '%s\n' "$MODEL_NAME" > "$DIR/models/selected"

log "3/5 installing app + launcher scripts"
ROOT_SRC="$(cd "$(dirname "$0")/.." && pwd)"
cp -f "$ROOT_SRC/app/server.py" "$DIR/app/server.py"
cp -f "$ROOT_SRC/app/search.py" "$DIR/app/search.py"
cp -f "$ROOT_SRC/app/static/"* "$DIR/app/static/"
cp -f "$ROOT_SRC/scripts/start-npu.sh" "$DIR/scripts/start-npu.sh"
cp -f "$ROOT_SRC/scripts/start-ui.sh" "$DIR/scripts/start-ui.sh"
cp -f "$ROOT_SRC/scripts/start-classifier.sh" "$DIR/scripts/start-classifier.sh"
cp -f "$ROOT_SRC/scripts/ask.sh" "$DIR/scripts/ask.sh"
cp -f "$ROOT_SRC/scripts/add-lfm3.sh" "$DIR/scripts/add-lfm3.sh"
chmod 755 "$DIR/scripts/"*.sh
chmod 644 "$DIR/app/server.py" "$DIR/app/search.py" "$DIR/app/static/"*

log "4/5 no boot hook without root — start the UI manually after each reboot"
log "   (Termux:Boot from F-Droid can auto-run scripts/start-ui.sh if you want)"

log "5/5 verification"
$PY -c "import ast; ast.parse(open('$DIR/app/server.py').read()); ast.parse(open('$DIR/app/search.py').read())"
sh -n "$DIR/scripts/start-npu.sh"
sh -n "$DIR/scripts/start-ui.sh"
[ -s "$DIR/models/selected" ] && [ -f "$DIR/models/$(cat "$DIR/models/selected")" ] || {
  echo "[install-noroot] ERROR: model selection invalid" >&2; exit 1; }

cat <<EOF

Done. Start the listener and the NPU engine (normal user, no root):

  nohup "$DIR/scripts/start-ui.sh" >"$DIR/ui.log" 2>&1 </dev/null &
  nohup "$DIR/scripts/start-npu.sh" >"$DIR/server.log" 2>&1 </dev/null &

Then open http://127.0.0.1:8080 in Chrome.

One-shot question: "$DIR/scripts/ask.sh" "What is 2+2?" 256

Measured here (non-root, HMX): prefill ~220-380 t/s, decode ~40 t/s, HTP0 only.
EOF
