#!/data/data/com.termux/files/usr/bin/bash
# One-shot installer: NPU runtime + default Q4_0 model + web UI.
# Run as root from the repo root, e.g. after `sudo su`:
#   bash scripts/install.sh
# Verified on Xiaomi Pad 7 (SM7675 / Hexagon v73); works on other v73+ Snapdragons.
set -eu

REPO="saksham-991/hexagon-v73-npu-llm"
# Upstream llama.cpp build with the v73 HMX accuracy fixes (b12905 or newer).
# Do not swap this for the old npu-b1 asset: HMX returned inf there.
LLAMA_BUILD="${LLAMA_BUILD:-b12905}"
DIR=/data/local/tmp/qwen-npu
MODEL_URL="${MODEL_URL:-https://huggingface.co/mohommed/LFM3-1.7B-Frontier-SmartAgent-GGUF/resolve/main/lfm3-1.7b-frontier-q8_0.gguf}"
MODEL_NAME="${MODEL_NAME:-lfm3-1.7b-frontier-q8_0.gguf}"
# Pinned integrity for the default downloads (see install-noroot.sh).
RUNTIME_SHA256="${RUNTIME_SHA256:-d76369b6fabbeb69703d297b51ad5b6f37ca91213cba44ea101a036447d76153}"
MODEL_SHA256="${MODEL_SHA256:-9c1b87a411fecfc4c05c7fd23ad5ebcf02699cf70cc09572885530cea69befe4}"
MODEL_EXPECTED_SIZE=1846237984
PY="${PY:-/data/data/com.termux/files/usr/bin/python3}"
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


log() { echo "[install] $*"; }

mkdir -p /sdcard/npu-models 2>/dev/null || true

log "1/5 fetching llama.cpp $LLAMA_BUILD Snapdragon runtime (HMX-capable, v73)"
mkdir -p "$DIR"
TMP=$(mktemp -d)
URL="https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_BUILD/llama-${LLAMA_BUILD}-bin-android-arm64-snapdragon.tar.gz"
curl -fL --retry 3 "$URL" -o "$TMP/runtime.tar.gz"
[ "$LLAMA_BUILD" = "b12905" ] || RUNTIME_SHA256=""
verify_sha256 "$TMP/runtime.tar.gz" "$RUNTIME_SHA256" "llama.cpp $LLAMA_BUILD runtime"
# Official archive has a single top-level directory (llama-bNNNNN/).
tar -xzf "$TMP/runtime.tar.gz" -C "$DIR" --strip-components=1
chmod 755 "$DIR/bin"/* 2>/dev/null || true
chmod 755 "$DIR/lib"/*.so 2>/dev/null || true
rm -rf "$TMP"
[ -x "$DIR/bin/llama-server" ] || { echo "[install] ERROR: llama-server missing" >&2; exit 1; }
[ -f "$DIR/lib/libggml-htp-v73.so" ] || { echo "[install] ERROR: v73 HTP kernel missing" >&2; exit 1; }
VER=$(LD_LIBRARY_PATH="$DIR/lib:/vendor/lib64" "$DIR/bin/llama-server" --version 2>&1 || true)
case "$VER" in
  *"$LLAMA_BUILD"*) log "runtime: $VER" ;;
  *) log "WARNING: unexpected runtime version: $VER" ;;
esac

log "2/5 model: $MODEL_NAME (LFM3-1.7B-Frontier Q8_0, ~1.84 GB)"
mkdir -p "$DIR/models"
if [ -f "$DIR/models/$MODEL_NAME" ]; then
  size=$(stat -c %s "$DIR/models/$MODEL_NAME" 2>/dev/null || echo 0)
  if [ "$size" = "$MODEL_EXPECTED_SIZE" ] || { [ -z "$MODEL_SHA256" ] && [ "$size" -gt 0 ]; }; then
    verify_sha256 "$DIR/models/$MODEL_NAME" "$MODEL_SHA256" "existing $MODEL_NAME"
    log "already present and verified ($size bytes), skipping download"
  else
    log "existing model has wrong size ($size, expected $MODEL_EXPECTED_SIZE), re-downloading"
    rm -f "$DIR/models/$MODEL_NAME"
  fi
fi
if [ ! -f "$DIR/models/$MODEL_NAME" ]; then
  curl -fL --retry 3 -o "$DIR/models/$MODEL_NAME.tmp" "$MODEL_URL"
  size=$(stat -c %s "$DIR/models/$MODEL_NAME.tmp" 2>/dev/null || echo 0)
  if [ -n "$MODEL_SHA256" ] && [ "$size" != "$MODEL_EXPECTED_SIZE" ]; then
    echo "[install] ERROR: downloaded model size $size != expected $MODEL_EXPECTED_SIZE" >&2; exit 1
  fi
  verify_sha256 "$DIR/models/$MODEL_NAME.tmp" "$MODEL_SHA256" "$MODEL_NAME"
  mv "$DIR/models/$MODEL_NAME.tmp" "$DIR/models/$MODEL_NAME"
fi
printf '%s\n' "$MODEL_NAME" > "$DIR/models/selected"
log "selected model: $(cat "$DIR/models/selected")"

log "3/5 installing app + launcher scripts"
ROOT_SRC="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$DIR/app/static" "$DIR/scripts"
cp -f "$ROOT_SRC/app/server.py" "$DIR/app/server.py"
cp -f "$ROOT_SRC/app/search.py" "$DIR/app/search.py"
cp -f "$ROOT_SRC/app/lessons.py" "$DIR/app/lessons.py"
mkdir -p "$DIR/bin"
cp -f "$ROOT_SRC/scripts/qwensearch.sh" "$DIR/bin/qwensearch"
[ -x "$DIR/bin/qwensearch" ] || chmod 755 "$DIR/bin/qwensearch"
cp -f "$ROOT_SRC/app/static/"* "$DIR/app/static/"
cp -f "$ROOT_SRC/scripts/"*.sh "$DIR/scripts/"
chmod 755 "$DIR/scripts"/*.sh "$DIR/bin/qwensearch"
chmod 644 "$DIR/app/server.py" "$DIR/app/search.py" "$DIR/app/lessons.py" "$DIR/app/static/"*

log "4/5 installing boot listener (starts UI on :8080 at boot, model stays unloaded)"
if [ -d /data/adb/service.d ]; then
  cp -f "$ROOT_SRC/scripts/99-npu-ui.sh" /data/adb/service.d/99-npu-ui.sh
  chmod 755 /data/adb/service.d/99-npu-ui.sh
  log "boot hook installed"
else
  log "no /data/adb/service.d (KernelSU/Magisk) — skipped; start UI manually"
fi

log "5/5 verification"
"$PY" -c "import ast; [ast.parse(open(f).read()) for f in ('$DIR/app/server.py','$DIR/app/search.py','$DIR/app/lessons.py')]"
(cd "$DIR/app" && "$PY" -c "import lessons, search; print('[install] app imports OK')")
[ -x "$DIR/bin/qwensearch" ] || { echo "[install] ERROR: qwensearch not installed to $DIR/bin" >&2; exit 1; }
sh -n "$DIR/scripts/start-npu.sh"
sh -n "$DIR/scripts/start-ui.sh"
[ -s "$DIR/models/selected" ] && [ -f "$DIR/models/$(cat "$DIR/models/selected")" ] || { echo "[install] ERROR: model selection invalid" >&2; exit 1; }
log "OK"

cat <<'EOF'

Done. Now start the UI (it auto-loads the model when a page connects):

  setsid /data/local/tmp/qwen-npu/scripts/start-ui.sh \
    >/data/local/tmp/qwen-npu/ui.log 2>&1 </dev/null &

Then open http://127.0.0.1:8080 in Chrome.

One-shot question: su -c '/data/local/tmp/qwen-npu/scripts/ask.sh "question" 256'
EOF
