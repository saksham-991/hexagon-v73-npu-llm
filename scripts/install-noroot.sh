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
# Pinned integrity for the default downloads (b12905 runtime + default
# model). Set MODEL_SHA256="" / RUNTIME_SHA256="" only together with a
# custom MODEL_URL/LLAMA_BUILD of your own.
RUNTIME_SHA256="${RUNTIME_SHA256:-d76369b6fabbeb69703d297b51ad5b6f37ca91213cba44ea101a036447d76153}"
MODEL_SHA256="${MODEL_SHA256:-9c1b87a411fecfc4c05c7fd23ad5ebcf02699cf70cc09572885530cea69befe4}"
MODEL_EXPECTED_SIZE=1846237984
PY=/data/data/com.termux/files/usr/bin/python3
# Verify a downloaded file against a pinned SHA-256 (skipped, with a loud
# warning, only when the expected hash is explicitly emptied — e.g. when
# overriding MODEL_URL/LLAMA_BUILD with your own build).
verify_sha256() { # verify_sha256 <file> <expected-sha256> <label>
  _f=$1; _exp=$2; _label=$3
  if [ -z "$_exp" ]; then log "WARN: no expected sha256 for $_label, skipping integrity check"; return 0; fi
  if command -v sha256sum >/dev/null 2>&1; then
    echo "$_exp  $_f" | sha256sum -c - >/dev/null 2>&1 || { echo "[install] ERROR: sha256 mismatch for $_label" >&2; exit 1; }
  else
    _py=${PY:-python3}
    "$_py" -c "import hashlib,sys; h=hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest(); sys.exit(0 if h==sys.argv[2] else 1)" "$_f" "$_exp"       || { echo "[install] ERROR: sha256 mismatch for $_label" >&2; exit 1; }
  fi
  log "sha256 verified: $_label"
}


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
[ "$LLAMA_BUILD" = "b12905" ] || RUNTIME_SHA256=""
verify_sha256 "$TMP/runtime.tar.gz" "$RUNTIME_SHA256" "llama.cpp $LLAMA_BUILD runtime"
tar -xzf "$TMP/runtime.tar.gz" -C "$DIR" --strip-components=1
chmod 755 "$DIR/bin"/* 2>/dev/null || true
chmod 755 "$DIR/lib"/*.so 2>/dev/null || true
rm -rf "$TMP"
[ -x "$DIR/bin/llama-server" ] || { echo "[install-noroot] ERROR: llama-server missing" >&2; exit 1; }
[ -f "$DIR/lib/libggml-htp-v73.so" ] || { echo "[install-noroot] ERROR: v73 HTP kernel missing" >&2; exit 1; }

log "2/5 model: $MODEL_NAME (~1.8 GB)"
if [ -f "$DIR/models/$MODEL_NAME" ]; then
  size=$(stat -c %s "$DIR/models/$MODEL_NAME" 2>/dev/null || echo 0)
  if [ "$size" = "$MODEL_EXPECTED_SIZE" ] || { [ -z "$MODEL_SHA256" ] && [ "$size" -gt 0 ]; }; then
    verify_sha256 "$DIR/models/$MODEL_NAME" "$MODEL_SHA256" "existing $MODEL_NAME"
    log "already present and verified ($size bytes)"
  else
    log "existing file has wrong size ($size, expected $MODEL_EXPECTED_SIZE), re-downloading"
    rm -f "$DIR/models/$MODEL_NAME"
  fi
fi
if [ ! -f "$DIR/models/$MODEL_NAME" ]; then
  curl -fL --retry 3 -o "$DIR/models/$MODEL_NAME.tmp" "$MODEL_URL"
  size=$(stat -c %s "$DIR/models/$MODEL_NAME.tmp" 2>/dev/null || echo 0)
  if [ -n "$MODEL_SHA256" ] && [ "$size" != "$MODEL_EXPECTED_SIZE" ]; then
    echo "[install-noroot] ERROR: downloaded model size $size != expected $MODEL_EXPECTED_SIZE" >&2; exit 1
  fi
  verify_sha256 "$DIR/models/$MODEL_NAME.tmp" "$MODEL_SHA256" "$MODEL_NAME"
  mv "$DIR/models/$MODEL_NAME.tmp" "$DIR/models/$MODEL_NAME"
fi
printf '%s\n' "$MODEL_NAME" > "$DIR/models/selected"

log "3/5 installing app + launcher scripts"
ROOT_SRC="$(cd "$(dirname "$0")/.." && pwd)"
cp -f "$ROOT_SRC/app/server.py" "$DIR/app/server.py"
cp -f "$ROOT_SRC/app/search.py" "$DIR/app/search.py"
cp -f "$ROOT_SRC/app/lessons.py" "$DIR/app/lessons.py"
cp -f "$ROOT_SRC/app/static/"* "$DIR/app/static/"
cp -f "$ROOT_SRC/scripts/start-npu.sh" "$DIR/scripts/start-npu.sh"
cp -f "$ROOT_SRC/scripts/start-ui.sh" "$DIR/scripts/start-ui.sh"
cp -f "$ROOT_SRC/scripts/start-classifier.sh" "$DIR/scripts/start-classifier.sh"
cp -f "$ROOT_SRC/scripts/ask.sh" "$DIR/scripts/ask.sh"
cp -f "$ROOT_SRC/scripts/add-lfm3.sh" "$DIR/scripts/add-lfm3.sh"
cp -f "$ROOT_SRC/scripts/qwensearch.sh" "$DIR/scripts/qwensearch.sh"
# server.py looks for qwensearch in $ENGINE_DIR/bin (falling back to PATH);
# install it there too, or the research loop silently searches nothing.
mkdir -p "$DIR/bin"
cp -f "$ROOT_SRC/scripts/qwensearch.sh" "$DIR/bin/qwensearch"
chmod 755 "$DIR/scripts/"*.sh "$DIR/bin/qwensearch"
chmod 644 "$DIR/app/server.py" "$DIR/app/search.py" "$DIR/app/lessons.py" "$DIR/app/static/"*

log "4/5 no boot hook without root — start the UI manually after each reboot"
log "   (Termux:Boot from F-Droid can auto-run scripts/start-ui.sh if you want)"

log "5/5 verification"
$PY -c "import ast; [ast.parse(open(f).read()) for f in ('$DIR/app/server.py','$DIR/app/search.py','$DIR/app/lessons.py')]"
(cd "$DIR/app" && "$PY" -c "import lessons, search; print('[install-noroot] app imports OK')")
[ -x "$DIR/bin/qwensearch" ] || { echo "[install-noroot] ERROR: qwensearch not installed to $DIR/bin" >&2; exit 1; }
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

Measured by the author on Xiaomi Pad 7 (non-root, HMX): prefill ~220-380 t/s,
decode ~40 t/s, HTP0 only. See README "Performance claims" for provenance.
EOF
