#!/data/data/com.termux/files/usr/bin/bash
# Add an NPU-usable LFM3-1.7B quant to the models folder.
# Works as root or as a normal Termux user; DIR is derived from this script.
set -eu

DIR="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$DIR/models"

NAME="LFM3-1.7B-QAD-Q4_0.gguf"
URL="https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf"

if [ -f "$DIR/models/$NAME" ]; then
  size=$(stat -c %s "$DIR/models/$NAME" 2>/dev/null || echo 0)
  if [ "$size" -gt 900000000 ]; then
    echo "[lfm3] already present: $NAME ($size bytes)"
    printf '%s\n' "$NAME" > "$DIR/models/selected"
    exit 0
  fi
  rm -f "$DIR/models/$NAME"
fi

echo "[lfm3] downloading $NAME (QAD-Q4_0, ~1.0 GB, NPU-compatible) ..."
curl -fL --retry 3 -o "$DIR/models/$NAME.tmp" "$URL"
mv "$DIR/models/$NAME.tmp" "$DIR/models/$NAME"
printf '%s\n' "$NAME" > "$DIR/models/selected"
echo "[lfm3] installed $NAME ($(stat -c %s "$DIR/models/$NAME") bytes)"
echo "[lfm3] reload the page and pick it in the header dropdown."
