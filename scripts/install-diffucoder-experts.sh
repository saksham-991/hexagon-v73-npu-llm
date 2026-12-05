#!/data/data/com.termux/files/usr/bin/bash
# Install the 8 DiffuCoder-7B domain expert blobs into app-private storage.
# Only one blob is loaded at a time; the others stay on UFS flash. No root.
set -eu

SRC="$(cd "$(dirname "$0")/.." && pwd)"
MANIFEST="$SRC/experts/domains.json"
D="${NPU_DIR:-$HOME/npu-runtime}"
DEST="$D/models/experts"
MIN_BYTES=200000000
PY=/data/data/com.termux/files/usr/bin/python3

log() { echo "[install-experts] $*"; }

mkdir -p "$DEST"

URL=$($PY - "$MANIFEST" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
print(m["assets_url"].rstrip("/"))
PY
)

$PY - "$MANIFEST" <<'PY' | while IFS='|' read -r asset id; do
import json, sys
m = json.load(open(sys.argv[1]))
for e in m["experts"]:
    print(f"{e['asset']}|{e['id']}")
PY
  out="$DEST/$asset"
  size=0
  [ -f "$out" ] && size=$(stat -c %s "$out" 2>/dev/null || echo 0)
  if [ "$size" -ge "$MIN_BYTES" ]; then
    log "$id: already present ($((size / 1000000)) MB)"
    continue
  fi
  log "$id: downloading $asset (~1 GB)"
  curl -fL --retry 3 -o "$out.tmp" "$URL/$asset"
  mv "$out.tmp" "$out"
done

cp -f "$MANIFEST" "$DEST/domains.json"

log "installed experts:"
du -h "$DEST"/*.gguf | sort -h
log "only the active blob is loaded; resident NPU weights ~$(du -h "$DEST"/*.gguf | head -1 | cut -f1) per expert"
log "restart the UI to pick up routing:  nohup \"$D/scripts/start-ui.sh\" >\"$D/ui.log\" 2>&1 </dev/null &"
