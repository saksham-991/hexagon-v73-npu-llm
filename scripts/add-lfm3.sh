#!/data/data/com.termux/files/usr/bin/bash
# Add the NPU-usable LFM3-1.7B quant (QAD-Q4_0) to the models folder.
# Run as root: bash scripts/add-lfm3.sh
set -eu

DIR=/data/local/tmp/qwen-npu
mkdir -p "$DIR/models"

NAME="LFM3-1.7B-Q4_0.gguf"
URL="https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf"

if [ -f "$DIR/models/$NAME" ]; then
  size=$(stat -c %s "$DIR/models/$NAME" 2>/dev/null || echo 0)
  if [ "$size" -gt 900000000 ]; then
    echo "[lfm3] already present: $NAME ($size bytes)"
    exit 0
  fi
  rm -f "$DIR/models/$NAME"
fi

echo "[lfm3] downloading $NAME (QAD-Q4_0, ~1.0 GB, NPU-compatible) ..."
curl -fL --retry 3 -o "$DIR/models/$NAME.tmp" "$URL"
mv "$DIR/models/$NAME.tmp" "$DIR/models/$NAME"
echo "[lfm3] installed $NAME ($(stat -c %s "$DIR/models/$NAME") bytes)"
echo "[lfm3] reload the page and pick it in the header dropdown."
