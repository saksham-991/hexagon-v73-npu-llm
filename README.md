# NPU LLM - local AI on Qualcomm Hexagon (v73+)

Local chat stack for Snapdragon Android devices with a Hexagon v73 or newer
NPU. Inference runs on the NPU only (`--device HTP0 -ngl 99`) with HMX tensor
cores enabled, no CPU or GPU tensor offload. The runtime ships HTP kernels for
v73, v75, v79, v81 and v85.

Developed and verified on a Xiaomi Pad 7 (2410CRP4CG, codename `uke`,
Snapdragon 7+ Gen 3 / SM7675, Hexagon v73, Android 16 / crDroid 12.2), as an
unprivileged Termux user (`u0_aNNN`), with no root.

## Default model

`LFM3-1.7B-Frontier-SmartAgent` Q8_0 (`lfm3-1.7b-frontier-q8_0.gguf`, ~1.84 GB)
from `mohommed/LFM3-1.7B-Frontier-SmartAgent-GGUF`. It is a 1.7B LFM3
fine-tune with a 4-stage thinking protocol and tool calling.

## Measured on the tablet

| Workload | Prefill | Decode | Notes |
|---|---|---|---|
| LFM3-1.7B-Frontier Q8_0 | ~620 t/s | ~26 t/s | HTP0, HMX, b1024/t4 |
| Qwen3-1.7B Q4_0 | ~250 t/s | ~40 t/s | HTP0, HMX |

Engine footprint at 16K context: **2471 MB** (measured as the MemAvailable
delta). Decode is bandwidth-bound: 1.8 GB of Q8_0 weights x 26 t/s is about
47 GB/s of the device's 60 GB/s LPDDR5X ceiling. Q4_0 weights roughly halve
the bytes per token and are faster, at a quality cost.

## Requirements

- Snapdragon device with Hexagon v73+ (no root needed)
- Termux from F-Droid, internet access
- About 2.5 GB free RAM for the 1.7B Q8_0 model at 16K context
- `libcdsprpc.so` must be a public vendor library (checked below)

Check compatibility first:

```bash
bash scripts/check-device.sh
```

## Install (non-root)

```bash
pkg update -y && pkg install -y git curl python
git clone https://github.com/saksham-991/hexagon-v73-npu-llm "$HOME/npu-llm"
cd "$HOME/npu-llm"
git checkout -B LATEST origin/LATEST
bash scripts/check-device.sh
bash scripts/install-noroot.sh
```

The installer downloads the prebuilt llama.cpp Snapdragon runtime
(`b12905`) and the default LFM3 Q8_0 model into `$HOME/npu-runtime`, copies
the web UI and launcher scripts, and writes `models/selected`.

## Run

```bash
D="$HOME/npu-runtime"
nohup "$D/scripts/start-ui.sh"  >"$D/ui.log"     2>&1 </dev/null &
nohup "$D/scripts/start-npu.sh" >"$D/server.log" 2>&1 </dev/null &
sleep 8
curl http://127.0.0.1:8080/api/health
```

Open `http://127.0.0.1:8080` in Chrome. There is no boot hook without root;
paste the block again after a reboot, or use Termux:Boot.

The engine unloads after 90 seconds idle by default (`IDLE_TIMEOUT`).

## Models

Put any compatible GGUF in one of these folders and pick it in the header
dropdown:

- `$HOME/npu-runtime/models/`
- `/sdcard/npu-models/` (run `termux-setup-storage` once if Termux cannot see it)

Supported on the NPU: Q4_0, Q8_0, MXFP4, FP32. Q4_K, Q5_K and Q6_K fall back
to CPU and are very slow. Keep weights plus KV within about 2 GB for 16K
context.

Switch from the API:

```bash
curl -X POST http://127.0.0.1:8080/api/models/select \
  -H 'Content-Type: application/json' \
  -d '{"name":"lfm3-1.7b-frontier-q8_0.gguf"}'
```

## Claude Code CLI on the NPU

The companion repository **claude-grun-npu** runs the official Claude Code CLI
natively on Termux (glibc-runner, no proot or chroot) against this same NPU
runtime, with a local Anthropic-to-OpenAI shim, lossless state handoff and
copy-paste install steps:

https://github.com/saksham-991/claude-grun-npu

## NPU flags

```
# GGML_HEXAGON_MM_SELECT must stay UNSET  -> HMX enabled
GGML_HEXAGON_FA_SELECT=1    # corrected v73 attention path
-fa on
GGML_HEXAGON_OPPOLL=0       # no busy-spin on the prime core (default)
GGML_HEXAGON_OPQUEUE=32
GGML_HEXAGON_POWER_MODE=burst
--device HTP0 -ngl 99
```

OPPOLL=1 gains about 3 t/s decode but pegs one CPU core at 100 percent.
Leave it at 0 unless you explicitly want that trade.

## Layout

```
app/server.py             chat UI, proxy, engine lifecycle, research loop
app/search.py             live web search, ranking, parallel page reading
app/static/               web UI
scripts/check-device.sh   Hexagon/NPU compatibility check
scripts/install-noroot.sh one-shot non-root installer
scripts/install.sh        root installer (boot hook, /data/local/tmp)
scripts/start-ui.sh       UI listener on :8080
scripts/start-npu.sh      llama-server on HTP0 :8090
scripts/ask.sh            one-shot llama-cli with the same NPU flags
android/                  Android wrapper and sysmon app sources
distill/                  datasets, generators, training and GGUF export
.github/workflows/        APK and CPU LoRA builds
```

## Search

The UI has a research loop: the model issues its own queries, the server
queries all sources (DuckDuckGo, Bing, Wikipedia, StackExchange, arXiv, Hacker
News, GitHub releases), validates results against the query terms, reads the
top-ranked pages in parallel, keeps only the relevant sentences, and stores a
token-capped evidence ledger. It stops when the model can answer or after
three rounds without new evidence. Compaction is token-based with a fixed
reserve, so it cannot overflow the context it is rescuing.

### Enabling real Google search

Scraped engines are unreliable from mobile IPs. Any of these keys turns on a
real Google-ranked source (kept out of git, in the environment or in
`~/npu-runtime/search.env`):

```bash
# Gemini grounding (Google AI Studio key)
GEMINI_API_KEY=...          # Google grounding via Gemini
EXA_API_KEY=...             # Exa semantic search
# or the canonical Custom Search JSON API
GOOGLE_CSE_API_KEY=... GOOGLE_CSE_ID=...
```

Without a key the search still works through the remaining sources
(DuckDuckGo, Bing, Wikipedia, StackExchange, arXiv, Hacker News, GitHub).

## Troubleshooting

- Engine stays red: `cat "$HOME/npu-runtime/server.log"`; check
  `models/selected` points at an existing `.gguf`.
- Garbage answers: confirm `llama-server --version` is build 12905 or newer.
- Permission denied: do not run binaries from `/data/local/tmp`; it is
  noexec for apps. Use `~/npu-runtime`.
- Port already bound: `curl -X POST http://127.0.0.1:8080/api/engine/stop`,
  then retry.
- Slow generation: close heavy apps; RAM pressure evicts pinned NPU weights.
- No search results: some networks block the search engines; GitHub and
  StackExchange sources still work.

## Reproducibility

Both installers fetch:

```
https://github.com/ggml-org/llama.cpp/releases/download/b12905/llama-b12905-bin-android-arm64-snapdragon.tar.gz
```

Override with `LLAMA_BUILD=b12905 bash scripts/install-noroot.sh`. Model
override: `MODEL_URL=... MODEL_NAME=... bash scripts/install-noroot.sh`.

MIT licensed.
