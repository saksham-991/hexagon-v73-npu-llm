#!/data/data/com.termux/files/usr/bin/bash
# setup-opencode-npu.sh — fully reproducible OpenCode (V2) +
# LFM3-1.7B-on-Hexagon-NPU setup for non-root Termux on Snapdragon Android
# (verified: Xiaomi Pad 7, SM7675 / Hexagon v73, Android 16). Run from this
# repo's checkout. Idempotent: safe to re-run; existing config files are
# backed up before any change and only rewritten if the managed keys differ.
#
# Usage:
#   bash scripts/setup-opencode-npu.sh              full install + verify (+ smoke test)
#   bash scripts/setup-opencode-npu.sh --check      read-only verification
#   bash scripts/setup-opencode-npu.sh --skip-smoke full install, no live test
#
# Env overrides:
#   NPU_DIR                          runtime dir (default ~/npu-runtime)
#   OPENCODE_NPU_SET_DEFAULT=0       don't set npu model as OpenCode default
#   OPENCODE_NPU_SMOKE=0             skip the live smoke completion
#   NPU_IDLE_TIMEOUT / NPU_CPU_PIN / NPU_OPPOLL   passed to the proxy env
#                                                (see README "Fast flags")
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
NPU_DIR="${NPU_DIR:-$HOME/npu-runtime}"
HEXAGON_REPO="${HEXAGON_REPO:-$REPO_DIR}"
CFG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/opencode"
PROXY_PORT="${NPU_PROXY_PORT:-8090}"
MODEL_NAME="LFM3-1.7B-QAD-Q4_0.gguf"
MODEL_URL="https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf"
MODEL_EXPECTED_SIZE=1049615680
OPENCODE_CFG="$CFG_DIR/opencode.json"
CLI_CFG="$CFG_DIR/cli.json"
PLUGIN_DIR="$CFG_DIR/plugins/qwensearch"
CHECK_MODE=0
SMOKE=1
[ "${OPENCODE_NPU_SMOKE:-1}" = "0" ] && SMOKE=0
for arg in "$@"; do
  case "$arg" in
    --check) CHECK_MODE=1 ;;
    --skip-smoke) SMOKE=0 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown arg: $arg" >&2; exit 2 ;;
  esac
done

log() { echo "[setup] $*"; }
pass=0; fail=0
ok()   { pass=$((pass+1)); echo "  PASS  $*"; }
bad()  { fail=$((fail+1)); echo "  FAIL  $*"; }
have() { command -v "$1" >/dev/null 2>&1; }

py_compile_ok() {
  python3 -c "import sys; compile(open(sys.argv[1]).read(), sys.argv[1], 'exec')" "$1" >/dev/null 2>&1
}

# --------------------------------------------------------------------------
# --check: read-only verification
# --------------------------------------------------------------------------
run_checks() {
  echo "== setup-opencode-npu checks =="
  if have opencode; then ok "opencode binary: $(opencode --version 2>/dev/null | head -1)"; else bad "opencode not found"; fi
  if have taskset; then ok "taskset (util-linux): $(command -v taskset)"; else bad "taskset missing (pkg install util-linux)"; fi
  [ -x "$NPU_DIR/bin/llama-server" ] && ok "llama-server executable" || bad "llama-server missing at $NPU_DIR/bin/llama-server"
  [ -f "$NPU_DIR/lib/libggml-htp-v73.so" ] && ok "Hexagon v73 HTP kernel present" || bad "libggml-htp-v73.so missing"
  local m="$NPU_DIR/models/$MODEL_NAME" sz=""
  if [ -f "$m" ]; then
    sz=$(stat -c %s "$m" 2>/dev/null || echo 0)
    [ "$sz" = "$MODEL_EXPECTED_SIZE" ] && ok "model $MODEL_NAME ($sz bytes)" || bad "model size $sz != expected $MODEL_EXPECTED_SIZE"
  else bad "model missing: $m"; fi
  [ "$(cat "$NPU_DIR/models/selected" 2>/dev/null)" = "$MODEL_NAME" ] && ok "models/selected = $MODEL_NAME" || bad "models/selected does not point at $MODEL_NAME"
  [ -x "$NPU_DIR/bin/qwensearch" ] && ok "qwensearch installed" || bad "qwensearch missing at $NPU_DIR/bin/qwensearch"
  if [ -f "$NPU_DIR/scripts/npu-opencode-proxy.py" ] && py_compile_ok "$NPU_DIR/scripts/npu-opencode-proxy.py"; then
    ok "proxy compiles"
  else bad "proxy missing or does not compile"; fi
  python3 - "$OPENCODE_CFG" "$PLUGIN_DIR" "$MODEL_NAME" <<'PY' && pass=$((pass+1)) || bad "opencode.json provider/model/plugin wiring"
import json, os, sys
cfg_path, plugin_dir, model_name = sys.argv[1:4]
cfg = json.load(open(cfg_path))
npu = cfg["providers"]["npu"]
assert npu["package"] == "@opencode/ai/providers/openai-compatible", "package"
s = npu["settings"]
assert s["baseURL"] == "http://127.0.0.1:8090/v1", "baseURL"
assert s["headerTimeout"] == 1800000 and s["chunkTimeout"] is False, "timeouts"
m = npu["models"]["lfm3-1.7b-q4_0"]
assert m["limit"] == {"context": 32768, "output": 32768}, "limit"
assert m["compatibility"]["reasoningField"] == "reasoning_content", "reasoningField"
assert os.path.join(plugin_dir) in cfg.get("plugins", []), "qwensearch plugin not listed"
if os.environ.get("OPENCODE_NPU_SET_DEFAULT", "1") != "0":
    assert cfg.get("model") == "npu/lfm3-1.7b-q4_0", "default model"
print("  PASS  opencode.json wiring")
PY
  python3 - "$CLI_CFG" <<'PY' && pass=$((pass+1)) || bad "cli.json session.thinking=show"
import json, sys
cli = json.load(open(sys.argv[1]))
assert cli.get("session", {}).get("thinking") == "show", "thinking"
print("  PASS  cli.json thinking=show")
PY
  grep -q "const BIN = \"$NPU_DIR/bin/qwensearch\"" "$PLUGIN_DIR/index.js" 2>/dev/null \
    && ok "qwensearch plugin BIN=$NPU_DIR/bin/qwensearch" || bad "qwensearch plugin BIN mismatch"
  local h=""
  h=$(curl -s -m 3 "http://127.0.0.1:$PROXY_PORT/health" 2>/dev/null || true)
  case "$h" in
    *'"status": "ok"'*'"cpu_pin": "0"'*|*'"cpu_pin": "0"'*'"status": "ok"'*)
      case "$h" in
        *'"resident": true'*) ok "proxy health (resident warm, cpu_pin 0)" ;;
        *) ok "proxy health (resident cold — spawns on first prompt, cpu_pin 0)" ;;
      esac ;;
    *) bad "proxy health unexpected: ${h:-<connection refused — proxy not running>}" ;;
  esac
  curl -s -m 3 "http://127.0.0.1:$PROXY_PORT/v1/models" 2>/dev/null | grep -q '"lfm3-1.7b-q4_0"' \
    && ok "proxy /v1/models lists lfm3-1.7b-q4_0" || bad "proxy /v1/models"
  echo "== $pass passed, $fail failed =="
  [ "$fail" -eq 0 ]
}

# --------------------------------------------------------------------------
# Full install
# --------------------------------------------------------------------------
merge_json() { # merge_json <file> <python-snippet-file>
  # backs up, applies the snippet (which mutates `data`), writes only on change
  local f="$1" snip="$2"
  mkdir -p "$(dirname "$f")"
  [ -f "$f" ] && cp -f "$f" "$f.bak.$(date +%s)"
  CFG_FILE="$f" SNIP="$snip" python3 - <<'PY'
import json, os
path = os.environ["CFG_FILE"]
try:
    data = json.load(open(path)) if os.path.exists(path) and os.path.getsize(path) else {}
except Exception as e:
    raise SystemExit(f"ERROR: {path} is not valid JSON ({e}); fix it manually, aborting")
if not isinstance(data, dict):
    raise SystemExit(f"ERROR: {path} top level is not an object; fix it manually, aborting")
before = json.dumps(data, indent=2, sort_keys=True)
exec(compile(open(os.environ["SNIP"]).read(), "snippet", "exec"), {"data": data})
after = json.dumps(data, indent=2, sort_keys=True)
if before == after:
    print(f"  unchanged: {path}")
else:
    with open(path, "w") as fh:
        fh.write(json.dumps(data, indent=2) + "\n")
    print(f"  updated:   {path}")
PY
}

install_all() {
  [ -n "${PREFIX:-}" ] || { echo "ERROR: run this inside Termux." >&2; exit 1; }
  log "1/8 base packages (git curl python util-linux/taskset)"
  pkg update -y >/dev/null
  pkg install -y git curl python util-linux >/dev/null

  log "2/8 OpenCode via bd-loser/opencode-bionic (stable channel)"
  if ! have opencode; then
    OPENCODE_CHANNEL="${OPENCODE_CHANNEL:-stable}" \
      curl -fsSL https://raw.githubusercontent.com/bd-loser/opencode-bionic/main/repo-setup.sh | bash
  fi
  log "opencode $(opencode --version | head -1)"

  log "3/8 Hexagon runtime + exact LFM3 model (~/npu-runtime)"
  if [ ! -x "$NPU_DIR/bin/llama-server" ]; then
    bash "$HEXAGON_REPO/scripts/check-device.sh" \
      || { echo "ERROR: device check failed (needs Snapdragon Hexagon v73+)." >&2; exit 1; }
    # Runtime b12905 is SHA-256-pinned by the installer; point its model
    # download at our exact Q4_0 file instead of the 1.8 GB default Q8_0.
    MODEL_NAME="$MODEL_NAME" MODEL_URL="$MODEL_URL" MODEL_SHA256="" \
      bash "$HEXAGON_REPO/scripts/install-noroot.sh"
  else
    log "runtime already present, skipping download"
  fi
  # Ensure the exact model file + selection regardless of installer path.
  mkdir -p "$NPU_DIR/models"
  local mf="$NPU_DIR/models/$MODEL_NAME" sz=0
  [ -f "$mf" ] && sz=$(stat -c %s "$mf" 2>/dev/null || echo 0)
  if [ "$sz" != "$MODEL_EXPECTED_SIZE" ]; then
    log "downloading $MODEL_NAME ($MODEL_EXPECTED_SIZE bytes expected)"
    curl -fL --retry 3 -o "$mf.tmp" "$MODEL_URL"
    sz=$(stat -c %s "$mf.tmp" 2>/dev/null || echo 0)
    [ "$sz" = "$MODEL_EXPECTED_SIZE" ] || { echo "ERROR: model size $sz != $MODEL_EXPECTED_SIZE" >&2; exit 1; }
    mv "$mf.tmp" "$mf"
  fi
  printf '%s\n' "$MODEL_NAME" > "$NPU_DIR/models/selected"
  # qwensearch binary (install-noroot.sh copies it; top up if absent).
  if [ ! -x "$NPU_DIR/bin/qwensearch" ] && [ -f "$HEXAGON_REPO/scripts/qwensearch.sh" ]; then
    mkdir -p "$NPU_DIR/bin"
    cp "$HEXAGON_REPO/scripts/qwensearch.sh" "$NPU_DIR/bin/qwensearch"
    chmod 755 "$NPU_DIR/bin/qwensearch"
  fi

  log "4/8 proxy overlay (resident upstream, live streaming, CPU0 pin)"
  mkdir -p "$NPU_DIR/scripts"
  cp "$REPO_DIR/scripts/npu-opencode-proxy.py" "$NPU_DIR/scripts/npu-opencode-proxy.py"
  cp "$REPO_DIR/scripts/start-opencode-npu.sh" "$NPU_DIR/scripts/start-opencode-npu.sh"
  chmod 755 "$NPU_DIR/scripts/start-opencode-npu.sh"
  py_compile_ok "$NPU_DIR/scripts/npu-opencode-proxy.py" || { echo "ERROR: proxy does not compile" >&2; exit 1; }

  log "5/8 OpenCode provider config (merge, backup, write-on-change)"
  local snip_cfg; snip_cfg=$(mktemp)
  cat > "$snip_cfg" <<'PY'
data["$schema"] = "https://opencode.ai/config.json"
if __import__("os").environ.get("OPENCODE_NPU_SET_DEFAULT", "1") != "0":
    data["model"] = "npu/lfm3-1.7b-q4_0"
data.setdefault("providers", {})["npu"] = {
    "name": "Hexagon NPU (local)",
    "package": "@opencode/ai/providers/openai-compatible",
    "settings": {
        "baseURL": "http://127.0.0.1:8090/v1",
        "apiKey": "npu-local",
        "headerTimeout": 1800000,
        "chunkTimeout": False,
    },
    "models": {
        "lfm3-1.7b-q4_0": {
            "name": "LFM3 1.7B Q4 (Hexagon HMX)",
            "family": "lfm3",
            "limit": {"context": 32768, "output": 32768},
            "capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
            "compatibility": {"reasoningField": "reasoning_content"},
        }
    },
}
plugin_abs = __import__("os").environ["PLUGIN_ABS"]
plugins = data.setdefault("plugins", [])
if plugin_abs not in plugins:
    plugins.append(plugin_abs)
PY
  PLUGIN_ABS="$PLUGIN_DIR" merge_json "$OPENCODE_CFG" "$snip_cfg"
  rm -f "$snip_cfg"

  log "6/8 TUI: show thinking (cli.json)"
  local snip_cli; snip_cli=$(mktemp)
  cat > "$snip_cli" <<'PY'
data["$schema"] = data.get("$schema", "https://opencode.ai/v2/cli.json")
data.setdefault("session", {})["thinking"] = "show"
PY
  merge_json "$CLI_CFG" "$snip_cli"
  rm -f "$snip_cli"

  log "7/8 qwensearch OpenCode plugin"
  mkdir -p "$PLUGIN_DIR"
  local plugin_tpl; plugin_tpl=$(mktemp)
  cat > "$plugin_tpl" <<'JS'
import { Plugin } from "@opencode/plugin"
import { execFile } from "node:child_process"

// qwensearch CLI from hexagon-v73-npu-llm (~/npu-runtime/bin/qwensearch).
// Its #!/usr/bin/env shebang does not resolve on Android, so invoke via bash.
// __QWENSEARCH_BIN__ is replaced by setup-opencode-npu.sh with the absolute path.
const BIN = "__QWENSEARCH_BIN__"

export default Plugin.define({
  id: "qwensearch",
  setup(ctx) {
    ctx.tool.transform((editor) => {
      editor.add({
        name: "qwensearch",
        description:
          "Search the web for current or external facts. Returns ranked results with titles, URLs and snippets (LangSearch/Google). Use when you need up-to-date information you do not reliably know.",
        input: {
          type: "object",
          properties: {
            query: { type: "string", description: "The search query" },
          },
          required: ["query"],
          additionalProperties: false,
        },
        execute: async (input, context) => {
          const query = String(input.query || "").slice(0, 300)
          const out = await new Promise((resolve) => {
            execFile(
              "bash",
              [BIN, query, "--num", "6", "--text"],
              { timeout: 120000, maxBuffer: 1024 * 1024, signal: context.signal },
              (err, stdout) => resolve(
                err ? `qwensearch error: ${err.message}` : String(stdout).slice(0, 6000)),
            )
          })
          await context.progress({ status: "qwensearch", query })
          return { content: out }
        },
      })
    })
  },
})
JS
  sed "s|__QWENSEARCH_BIN__|$NPU_DIR/bin/qwensearch|g" \
    "$plugin_tpl" > "$PLUGIN_DIR/index.js.tmp"
  rm -f "$plugin_tpl"
  if ! cmp -s "$PLUGIN_DIR/index.js.tmp" "$PLUGIN_DIR/index.js" 2>/dev/null; then
    mv "$PLUGIN_DIR/index.js.tmp" "$PLUGIN_DIR/index.js"
  else rm -f "$PLUGIN_DIR/index.js.tmp"; fi
  cat > "$PLUGIN_DIR/package.json.tmp" <<'JSON'
{
  "name": "qwensearch",
  "version": "1.0.0",
  "type": "module",
  "exports": { ".": "./index.js" },
  "dependencies": { "@opencode/plugin": "latest" }
}
JSON
  if ! cmp -s "$PLUGIN_DIR/package.json.tmp" "$PLUGIN_DIR/package.json" 2>/dev/null; then
    mv "$PLUGIN_DIR/package.json.tmp" "$PLUGIN_DIR/package.json"
  else rm -f "$PLUGIN_DIR/package.json.tmp"; fi

  log "8/8 start proxy + verify"
  sh "$NPU_DIR/scripts/start-opencode-npu.sh"
  # NOTE: a running proxy whose upstream idle-unloaded reports
  # resident:false and only respawns on a chat request (or at startup
  # prewarm) — so gate on proxy health here, let the smoke request below
  # trigger the spawn, and only then assert resident:true.
  local i h=""
  for i in $(seq 1 60); do
    h=$(curl -s -m 2 "http://127.0.0.1:$PROXY_PORT/health" 2>/dev/null || true)
    case "$h" in *'"status": "ok"'*) break ;; esac
    sleep 1
  done
  case "$h" in
    *'"status": "ok"'*) log "proxy healthy: $h" ;;
    *) echo "ERROR: proxy did not become healthy: ${h:-<no response>}; see $NPU_DIR/proxy.log" >&2; exit 1 ;;
  esac
  curl -s -m 3 "http://127.0.0.1:$PROXY_PORT/v1/models" | grep -q '"lfm3-1.7b-q4_0"' \
    || { echo "ERROR: /v1/models missing lfm3-1.7b-q4_0" >&2; exit 1; }
  if [ "$SMOKE" = "1" ]; then
    log "smoke test: tiny completion through the proxy (spawns upstream if cold)"
    PROXY_PORT="$PROXY_PORT" python3 - <<'PY'
import json, os, time, urllib.request
port = os.environ.get("PROXY_PORT", "8090")
payload = {"model": "lfm3-1.7b-q4_0",
           "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
           "max_tokens": 256, "stream": False}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json",
                                      "Authorization": "Bearer npu-local"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=300) as r:
    resp = json.loads(r.read())
msg = (resp.get("choices") or [{}])[0].get("message") or {}
assert msg.get("content") or msg.get("reasoning_content"), f"empty completion: {resp}"
print(f"  smoke OK in {time.time()-t0:.1f}s: content={msg.get('content')!r} "
      f"reasoning_chars={len(msg.get('reasoning_content') or '')}")
PY
    for i in $(seq 1 15); do
      h=$(curl -s -m 2 "http://127.0.0.1:$PROXY_PORT/health" 2>/dev/null || true)
      case "$h" in *'"resident": true'*) break ;; esac
      sleep 1
    done
    case "$h" in
      *'"resident": true'*) log "upstream resident after smoke: $h" ;;
      *) echo "ERROR: upstream not resident after smoke: $h; see $NPU_DIR/proxy.log" >&2; exit 1 ;;
    esac
  else
    log "smoke skipped: upstream spawns on first prompt if currently cold"
  fi
  cat <<EOF

Done. Use it:
  opencode            # LFM3 is the default model; /models to switch
  # after a reboot / Termux kill, restart the proxy once:
  sh $NPU_DIR/scripts/start-opencode-npu.sh
  curl http://127.0.0.1:$PROXY_PORT/health

Logs: $NPU_DIR/proxy.log  $NPU_DIR/proxy-upstream.log
EOF
}

if [ "$CHECK_MODE" = "1" ]; then
  run_checks
else
  install_all
fi
