# NPU LLM — local AI on the Hexagon NPU

Local chat stack tested on Xiaomi Pad 7 ** (Snapdragon 7+ Gen 3 / SM7675, Hexagon v73).
Inference runs **on the NPU only** (`--device HTP0 -ngl 99`) — no GPU or CPU layer offload.

Default model: **Qwen3-1.7B-Q4_0** (1.05 GB), 8192 context, real thinking toggle.
Other `Q4_0` GGUFs in the models folder are selectable at runtime (e.g. the
bundled LFM2-1.2B-Q4_0, or LFM3-1.7B via `scripts/add-lfm3.sh`). Only
Q4_0 / Q8_0 / MXFP4 / FP32 offload to HTP0.

---

## Quick start — copy / paste (no building)

Prerequisites: **Termux**, root (**KernelSU** or **Magisk**), and internet on the tablet.
Open Termux and paste these blocks one by one.

### 1. Install the two Termux packages (run as the normal Termux user)

```bash
pkg update -y && pkg install -y git curl
```

### 2. Become root

```bash
sudo su
```

### 3. Clone + install everything (runtime, model, UI, boot listener)

This downloads the pre-built NPU runtime from GitHub Releases and the Qwen3-1.7B
Q4_0 model from Hugging Face (~1.05 GB total). Nothing else needs manual setup.

```bash
if [ ! -d /data/local/tmp/qwen-npu-llm/.git ]; then
  git clone https://github.com/saksham-991/xiaomi-pad7-npu-llm /data/local/tmp/qwen-npu-llm
fi
cd /data/local/tmp/qwen-npu-llm
git fetch origin
git checkout -B LATEST origin/LATEST
bash scripts/install.sh
```

### 4. Start the UI listener

The model itself is **not** loaded yet — it loads automatically when you open the
page and unloads when you close it (or after 90 s idle).

```bash
if ! pgrep -f "python3 -u /data/local/tmp/qwen-npu/app/server.py" >/dev/null; then
  setsid /data/local/tmp/qwen-npu/scripts/start-ui.sh \
    >/data/local/tmp/qwen-npu/ui.log 2>&1 </dev/null &
fi
echo "Open http://127.0.0.1:8088 in Chrome"
```

### 5. Open the chat

Web UI:
```
http://127.0.0.1:8088
```

Or the **terminal UI** (Claude-Code-style, mouse + scroll, tool calling):
```bash
pip install textual rich
bash scripts/start-tui.sh
```
Keys: Enter send, Ctrl+T toggle think, Ctrl+L clear, Ctrl+M cycle model, Ctrl+C quit.

That's it. To get the same setup again after a reboot, nothing is needed — the
boot hook starts the UI listener automatically; the model load is on demand.

> The installer writes `models/selected` for you, so no manual config is required.
> Files are named after the actual model (e.g. `Qwen3-1.7B-Q4_0.gguf`), not vague
> names like `model_Q4.gguf`.

### Optional: add LFM3-1.7B (NPU-compatible QAD-Q4_0)

Still as root:

```bash
cd /data/local/tmp/qwen-npu-llm && bash scripts/add-lfm3.sh
```

This downloads `LFM3-1.7B-Q4_0.gguf` (~1.0 GB, QAD-Q4_0 quant, HTP0-compatible).
Reload the page and pick it in the header dropdown.

### Note on Q6_K / higher quants

Q6_K (and Q4_K / Q5_K) are **not supported on this NPU build** — they fall back
to CPU and run at ~0.5 t/s. Only **Q4_0** (and Q8_0 / MXFP4 / FP32) offload to
HTP0 at ~20 t/s. The installer therefore ships Q4_0 by default; do not drop
Q6_K/Q4_K files in expecting NPU speed.

---

## Features

- NPU-only inference (`llama.cpp` + `ggml-hexagon`, pinned `npu-b1` build)
- Chat UI: AMOLED/light themes, streaming, reasoning panel, sessions/history
- **Model picker** in the header: every GGUF in `/data/local/tmp/qwen-npu/models`,
  ✓ on the active one. Switching actually kills the old engine and starts the new
  one (fixed port-8090 bind race)
- **Thinking toggle** (Qwen3 `enable_thinking`): fast answers or chain-of-thought
- **On-demand loading**: model starts when a chat page connects, unloads when the
  page closes, with a 90 s idle watchdog as a safety net
- **Live health dot**: 1 s polling; red when the engine is down
- Keyless web search (Bing/DDG via reader proxy) with deep page excerpts
- Auto context compaction at 85%: lossless bullet summary, then continues
- IDE-style code blocks with syntax colours and per-block copy
- Separate **Pad7 SysMon** companion app (CPU/GPU/RAM/zram/disk/net/DSP + process lists)

---

## Daily use / manual control

Start the UI (returns immediately; the model is loaded by the page):

```bash
su -c '/data/local/tmp/qwen-npu/scripts/start-ui.sh'
```

Manual engine control:

```bash
curl -X POST http://127.0.0.1:8088/api/engine/start   # load model onto NPU
curl -X POST http://127.0.0.1:8088/api/engine/stop    # unload, free RAM
curl http://127.0.0.1:8088/api/health                 # {"llama":true,"ctx":8192,"model":"..."}
```

One-shot question from the shell:

```bash
su -c '/data/local/tmp/qwen-npu/scripts/ask.sh "What is 2+2?" 256'
```

---

## Models

Drop any compatible GGUF into `/data/local/tmp/qwen-npu/models/` and pick it in the header.

- Quantization: **Q4_0** (also Q8_0 / MXFP4 / FP32 when supported by the HTP build).
  Q4_K / Q5_K / Q6_K fall back to CPU — avoid those.
- Architecture must be supported by the pinned llama.cpp build and include a chat template.
- RAM: weights + KV must stay within ~2 GB pinned. At 8K context Qwen3-1.7B uses ~1.5–1.8 GB.
- The active model is remembered in `models/selected` (the installer sets it on first run).
- Override the download with `MODEL_URL` / `MODEL_NAME` env vars before running `install.sh`,
  e.g. `MODEL_URL=... MODEL_NAME=LFM2-1.2B-Q4_0.gguf bash scripts/install.sh`.

## NPU flags (do not change)

```
GGML_HEXAGON_MM_SELECT=1   # HMX matmul kernels return inf on v73
-fa off                    # flash-attention returns inf on v73
--device HTP0 -ngl 99
```

With these, all 1856 MUL_MAT and 358 norm/rope/softmax/glu backend tests pass and
output matches CPU at temperature 0.

---

## Layout

```
app/                  chat UI + proxy, search, summarizer, engine lifecycle API
scripts/install.sh    one-shot root installer (runtime + model + app + boot hook)
scripts/start-ui.sh   UI listener on :8088 (root; loads/unloads model on demand)
scripts/start-npu.sh   llama-server on HTP0 :8090
scripts/99-npu-ui.sh   boot hook -> /data/adb/service.d
android/              fullscreen wrapper sources (not required for the web UI)
android/sysmon/       Pad7 SysMon app sources
distill/              trace datasets, generators, training and GGUF export
.github/workflows/    APK builds and CPU LoRA training
```

## Troubleshooting

- **Engine stays red:** `su -c 'cat /data/local/tmp/qwen-npu/server.log'`; confirm root is
  granted to the shell and `models/selected` points at an existing `.gguf`.
- **Switching models fails:** check `server.log` for `couldn't bind HTTP server socket`.
  `curl -X POST http://127.0.0.1:8088/api/engine/stop` then try again.
- **Speed degraded:** close other heavy apps — RAM pressure evicts the pinned NPU weights.
- **UI not updating:** hard-reload the page (assets are versioned).
- **UI not there after reboot:** `su -c 'bash /data/local/tmp/qwen-npu-llm/scripts/install.sh'`
  reinstalls the boot hook.

---

## Reproducibility

The NPU runtime is a pinned pre-built release asset
`llama-cpp-hexagon-v73-android.tar.gz` from `releases/tag/npu-b1`. `install.sh`
fetches that exact asset via the GitHub API, so a fresh device gets the same
`llama-server`, `libggml-hexagon.so` and `libggml.so` every time. No local
NDK build is required. To redo the setup from scratch:

```bash
sudo su
rm -rf /data/local/tmp/qwen-npu
cd /data/local/tmp/qwen-npu-llm && git fetch origin && git checkout -B LATEST origin/LATEST
bash scripts/install.sh
```

---

MIT licensed.
