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

Provenance: these are the author's measurements on the Pad 7 above, with
per-configuration notes in `docs/DEVICE_NOTES.md`. They are not reproduced
by any benchmark script or log committed in this repo, and they vary
materially with model/quantisation and flags — e.g. the shipped
`start-npu.sh` runs `-b 256 -ub 256`, while the 620 t/s prefill figure was
measured at `-b 1024` with 4 threads. Treat the table as "what this
hardware did with these settings", not as expected performance on yours;
re-measure with `llama-bench` from the same runtime.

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

## OpenCode (V2) on the NPU — LFM3 1.7B, fastest flags

OpenCode talks to a small resident proxy (`scripts/npu-opencode-proxy.py`,
installed into `~/npu-runtime/scripts/`) that keeps **one** llama-server
warm on HTP0/HMX, streams reasoning live, and unloads after 300 s idle.
No resident model stays loaded between proxy restarts; the proxy itself
is tiny and is started once per boot/Termux session.

Copy-paste (from a fresh Termux; engine runtime install is in
[Install](#install-non-root) above — `scripts/setup-opencode-npu.sh`
reuses it if present and only downloads what's missing):

```bash
pkg install -y git curl python   # taskset (util-linux) is added by the setup script

# OpenCode for Termux (bd-loser/opencode-bionic, stable channel) — skip if installed
command -v opencode >/dev/null || \
  curl -fsSL https://raw.githubusercontent.com/bd-loser/opencode-bionic/main/repo-setup.sh | bash

cd "$HOME/npu-llm"                    # this repo's checkout (git checkout -B LATEST origin/LATEST)
# engine runtime if missing (pinned llama.cpp b12905 + exact LFM3 Q4_0 model):
#   bash scripts/check-device.sh && bash scripts/install-noroot.sh
bash scripts/setup-opencode-npu.sh    # proxy + provider config + plugin + start + smoke test

opencode                              # default model: npu/lfm3-1.7b-q4_0 (/models to switch)
bash scripts/setup-opencode-npu.sh --check   # read-only audit: 13 checks

# after a reboot / Termux kill, restart the proxy once:
sh ~/npu-runtime/scripts/start-opencode-npu.sh
curl http://127.0.0.1:8090/health     # {"status":"ok",...,"resident":true,"cpu_pin":"0"}
```

Full design, tunables and troubleshooting: [docs/OPENCODE-NPU.md](docs/OPENCODE-NPU.md).

### Good OC flags (the measured-fast configuration, all set by the script)

OpenCode provider `npu` in `~/.config/opencode/opencode.json`:

| Flag | Value | Why |
|---|---|---|
| `settings.baseURL` | `http://127.0.0.1:8090/v1` | the proxy above |
| `settings.headerTimeout` | `1800000` | first-step prefill (system+tools ≈5–8k tokens) can blank for tens of seconds; default 5 min is too tight for huge tool results |
| `settings.chunkTimeout` | `false` | no chunk-gap timeout while prefill/compaction runs |
| `compatibility.reasoningField` | `reasoning_content` | streamed `<think>` reasoning lands in OpenCode's thinking section (and is restored into history) |
| `limit` | `context 32768, output 32768` | matches proxy `NPU_CTX` |
| `capabilities` | `tools: true, input/output: text` | native tool calls pass through the proxy untouched |
| `cli.json session.thinking` | `"show"` | reasoning visible in the TUI (Ctrl+P → Open settings toggles it too) |

Proxy/upstream fast flags (in `scripts/npu-opencode-proxy.py`):

| Flag | Effect (measured on Xiaomi Pad 7) |
|---|---|
| Resident upstream, idle-unload 300 s + prewarm at start | Repeat/step requests reuse the slot KV prefix cache: a 5,353-token prompt reprocesses **4 tokens** (26.1 s → 1.5 s); live OpenCode steps went from 33–168 s/step to **0.5–0.8 s to first token** typical |
| True streaming (`stream:true` upstream, reasoning forwarded live) | First reasoning chunk at **0.4 s** vs nothing until the complete reply under the old buffered design; usage forwarded so OpenCode token counts work |
| `taskset -c 0` + `-t 1` (whole llama-server on one A520 core) | Free: 231 vs 229 t/s prefill vs unpinned `-t 4`; the spinner/control threads never touch prime/perf cores |
| `GGML_HEXAGON_OPPOLL=1` | Long-context decode 16.3 → **33.6 t/s**; idle cost pinned on CPU0 measured **0.00 s CPU over 5 s** |
| `--device HTP0 -ngl 99 -fa on -b 512 -ub 512 -np 1 --jinja --reasoning-format deepseek` | `-b/-ub 1024` measured no gain (228 vs 230 t/s); `GGML_HEXAGON_MM_SELECT` stays **unset** (HMX on), `FA_SELECT=1`, `OPQUEUE=32`, `POWER_MODE=burst` (see NPU flags below) |
| Rejected after measuring | q8_0 KV halves prefill (230 → 99 t/s); `--cache-reuse` no effect on divergent prefixes (23.5 s both ways) |

Expectation-setting: the **first** step after a cold start still pays the
full OpenCode prompt prefill (~20 s blank — no tokens exist during
prefill). Every step after reuses the cached prefix.

### Sources (OpenCode on Termux)

- OpenCode Termux install (apt repo + signing key): https://github.com/bd-loser/opencode-bionic — `repo-setup.sh` above, verified `opencode v2.5.1`, `stable` channel
- OpenCode providers (custom OpenAI-compatible provider shape used here): https://opencode.ai/docs/providers/
- OpenCode models (`compatibility.reasoningField`, limits, capabilities): https://opencode.ai/docs/models/
- OpenCode CLI/TUI settings (`session.thinking` in `~/.config/opencode/cli.json`): https://opencode.ai/docs/cli/config/
- Model catalog OpenCode ships from: https://models.dev
- llama.cpp Snapdragon runtime (b12905 tarball the installer SHA-pins): https://github.com/ggml-org/llama.cpp/releases/tag/b12905
- Exact model file: https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF (`LFM3-1.7B-QAD-Q4_0.gguf`, 1,049,615,680 bytes)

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

Exception: the OpenCode proxy (above) runs `OPPOLL=1` with the whole
llama-server pinned to CPU0 via `taskset -c 0` — measured long-context
decode roughly doubles (16 → 34 t/s) and idle CPU stays at 0.00 s over
5 s, because the polling only spins during inference on that one A520.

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
android/                  Android wrapper apps (main UI, desktop-keeper)
distill/                  datasets, generators, training and GGUF export
.github/workflows/        APK and CPU LoRA builds
```

## Search

Two layers: a ranked multi-source search, and a research loop that uses it.

### Sources

| Source | Needs a key | What it contributes |
| --- | --- | --- |
| Google Custom Search | `GOOGLE_CSE_API_KEY`, `GOOGLE_CSE_ID` | canonical Google ranking |
| Gemini grounding | `GEMINI_API_KEY` | Google-ranked results with a grounded answer |
| Exa | `EXA_API_KEY` | semantic web search with page text |
| DuckDuckGo, Bing | no | general web results (scraped, can be blocked) |
| Wikipedia | no | encyclopedic summaries |
| StackExchange | no | programming answers |
| arXiv | no | papers |
| Hacker News | no | community links |
| GitHub releases | no | authoritative version tags and dates |

All sources run in parallel for every query. Without keys the search still
works through the keyless sources.

### Keys

Step-by-step guide: [docs/SEARCH.md](docs/SEARCH.md).

Keys are read from the environment, or from a local file that stays out of
git: `~/npu-runtime/search.env` (mode 600), one `KEY=value` per line. Real
environment variables win over the file.

```bash
GEMINI_API_KEY=...
EXA_API_KEY=...
GOOGLE_CSE_API_KEY=... GOOGLE_CSE_ID=...
```

### Ranking

Results are merged by each engine's own order, then scored with a term weight
based on inverse document frequency in the result set. A rare term such as
"termux" outweighs a generic one such as "release". Scoring itself has no
site allowlist. One deliberate exception at filter time: results from
query-topic hint domains (`SITE_HINTS` in `app/search.py` — e.g. github.com
for code queries, ncert.nic.in for CBSE queries) are kept even if they score
below the relevance threshold. Hints bias inclusion; they are not an
allowlist, and non-hint results pass on score alone.

### Research loop

The model issues its own queries (there is no fixed number of searches). For
each one the server runs the `qwensearch` CLI (rank-by-rank), collects the
returned snippets, and adds them to a token-capped evidence ledger. Note
the research loop works from search snippets only — it does not fetch the
result pages. (The one-shot `search ...` command path through
`app/search.py` is the one that reads top pages in parallel and keeps only
query-matching sentences.) The loop stops when the model answers without a
tool call, or after three rounds that add no new evidence. Compaction is
token-based with a fixed reserve, so it cannot overflow the context it is
rescuing.

### Tunables

| Variable | Default | Meaning |
| --- | --- | --- |
| `SEARCH_TARGET_RESULTS` | `12` | results wanted before stopping |
| `SEARCH_MAX_QUERIES` | `10` | queries per search round |
| `SEARCH_MAX_RESULTS` | `20` | hard cap on returned results |
| `SEARCH_MAX_PAGES` | `4` | pages read in parallel |
| `SEARCH_EXCERPT_CHARS` | `900` | characters kept per page |
| `SEARCH_CONTEXT_CHARS` | `9000` | total excerpt budget |
| `SEARCH_DEADLINE_S` | `25` | wall-clock limit per search |

OpenCode reuses this stack two ways: the `qwensearch` plugin tool
(`~/.config/opencode/plugins/qwensearch`, installed by
`scripts/setup-opencode-npu.sh`) for native tool calls, and the proxy's
in-stream search-marker loop as a fallback (see the OpenCode section above).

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

Both installers fetch exactly these artifacts and verify their pinned
SHA-256 before use (runtime `d76369b6…`, default model `9c1b87a4…`,
1,846,237,984 bytes):

```
https://github.com/ggml-org/llama.cpp/releases/download/b12905/llama-b12905-bin-android-arm64-snapdragon.tar.gz
https://huggingface.co/mohommed/LFM3-1.7B-Frontier-SmartAgent-GGUF/resolve/main/lfm3-1.7b-frontier-q8_0.gguf
```

Override with `LLAMA_BUILD=b12905 bash scripts/install-noroot.sh`; a
non-`b12905` build or a custom `MODEL_URL`/`MODEL_NAME` skips the
corresponding checksum with a warning, unless you also set
`RUNTIME_SHA256=`/`MODEL_SHA256=` to your artifact's hash. The training
and conversion workflows pin `torch==2.7.1` and `transformers==4.51.3`
but leave smaller libraries (peft, datasets, …) floating; the Kaggle /
Colab / Modal training paths are not pinned at all (see `distill/`).

## Tests

```bash
python3 -m unittest discover -s tests -v   # app unit tests, stdlib only
```

## APK signing

`.github/workflows/main.yml` signs with a stable keystore taken from repo
secrets (`KEYSTORE_B64` + `KS_PASS`), or with an ephemeral per-run key if
those secrets are unset. The keystore is never uploaded as an artifact or
release asset. History note: an earlier scheme generated the key once,
hardcoded its password (`npuchat123`) in this repo, and published the
private keystore as a downloadable release asset. That key is public and
must be treated as compromised: rotate it (generate a new keystore, set
the two secrets, and expect existing installs to need a one-time
uninstall/reinstall because Android rejects updates signed by a different
key), and delete the old `signing` release if it still exists.

MIT licensed.
