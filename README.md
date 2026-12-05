# NPU LLM — local AI on Qualcomm Hexagon (v73+)

Local chat stack for **any Snapdragon Android device with a Hexagon v73 or newer
NPU** — not tied to Xiaomi. Developed and verified on a Xiaomi Pad 7
(SM7675 / Hexagon v73), but the runtime, installer and chat UI are generic:
inference runs **on the NPU only** (`--device HTP0 -ngl 99`) with no CPU or
Adreno/GPU tensor offload. Real **HMX** tensor cores are enabled (not the slow
HVX fallback). The bundled runtime also ships HTP kernels for v75, v79, v81 and
v85, so newer Hexagon generations are covered too.

## Device compatibility (paste this first, no root needed)

```bash
bash scripts/check-device.sh
```

Requirements: `libcdsprpc.so` must be a public vendor library, an unsigned cDSP
PD shell must exist, and ~2 GB RAM must be free for a 1.7B Q4_0 model. Tested on
SM7675 (Hexagon v73, Android 16). Other v73+ Snapdragons with the same vendor
setup work the same way.

Measured on-device with `LFM-3-Coder-Claude-Distill-Q4_0` (1.7B, Q4_0):

| | HMX (this setup) | Old HVX workaround |
|---|---|---|
| Prefill | **156–263 t/s** (~200 typical) | 60–66 t/s |
| Decode | **38–40 t/s** | 31–32 t/s |
| Answers | correct | correct |

> Requires llama.cpp **b12905+**. Older `npu-b1` builds return `inf` on v73 HMX
> and produce token soup; this installer fetches the fixed upstream build.

---

## Quick start — copy / paste, NO ROOT (nothing to build)

Prerequisites: **Termux** (F-Droid build), internet on the tablet. **No root,
no Magisk, no KernelSU.** Everything is installed into app-private storage
(`~/npu-runtime`). Verified as an unprivileged `u0_aNNN` Termux process.

### 1. Install the two Termux packages

```bash
pkg update -y && pkg install -y git curl
```

### 2. Clone + install (runtime, model, UI)

Downloads the pre-built **llama.cpp b12905 Snapdragon** runtime (HMX-capable,
includes `libggml-htp-v73.so`) and a Q4_0 model. No builds, no SDK, no `su`.

```bash
if [ ! -d "$HOME/npu-llm/.git" ]; then
  git clone https://github.com/saksham-991/hexagon-v73-npu-llm "$HOME/npu-llm"
fi
cd "$HOME/npu-llm"
git fetch origin
git checkout -B LATEST origin/LATEST
bash scripts/check-device.sh   # optional: confirm your Hexagon/NPU is compatible
bash scripts/install-noroot.sh
```

### 3. Start the listener and the NPU engine (still no root)

```bash
D="$HOME/npu-runtime"
for p in /proc/[0-9]*; do
  pid=${p#/proc/}
  [ "$pid" = "$$" ] && continue
  comm=$(cat "$p/comm" 2>/dev/null)
  cmd=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)
  case "$comm:$cmd" in
    llama-server*|*"$D/app/server.py"*) kill -9 "$pid" 2>/dev/null ;;
  esac
done
sleep 1
nohup "$D/scripts/start-ui.sh"   >"$D/ui.log"     2>&1 </dev/null &
nohup "$D/scripts/start-npu.sh"  >"$D/server.log" 2>&1 </dev/null &
sleep 8
curl http://127.0.0.1:8080/api/health
echo "Open http://127.0.0.1:8080 in Chrome"
```

### 4. Open the chat

```
http://127.0.0.1:8080
```

After a reboot, paste block 3 again (no-root has no boot hook). Termux:Boot
from F-Droid can automate it if you want.

> Measured non-root on this device: **217–228 t/s prefill, 39–42 t/s decode**,
> HTP0 only. CPU is ~10% of one core (control + tokenizer + FastRPC); tensor
> math is entirely on the Hexagon NPU. `GGML_HEXAGON_OPPOLL` is **off by
> default** here: with `=1` one core spins at 100% on the DSP queue for ~3 t/s
> more decode, and the scheduler puts that spinner on cpu7 (the Cortex-X4
> prime). `start-npu.sh` also pins every llama.cpp thread off the
> highest-capacity core via `taskset` (override with `NPU_CPU_MASK`). Re-enable
> polling with `GGML_HEXAGON_OPPOLL=1` only if you explicitly want those ~3 t/s.

---

## Optional: root install (boot hook + `/data/local/tmp`)

If you **do** have root and want the listener to start automatically at boot:

```bash
sudo su
cd /data/local/tmp/qwen-npu-llm 2>/dev/null || {
  git clone https://github.com/saksham-991/hexagon-v73-npu-llm /data/local/tmp/qwen-npu-llm
  cd /data/local/tmp/qwen-npu-llm
}
git fetch origin && git checkout -B LATEST origin/LATEST
bash scripts/install.sh
if ! pgrep -f "app/server.py" >/dev/null; then
  setsid /data/local/tmp/qwen-npu/scripts/start-ui.sh \
    >/data/local/tmp/qwen-npu/ui.log 2>&1 </dev/null &
fi
echo "Open http://127.0.0.1:8080 in Chrome"
```

The root installer adds `/data/adb/service.d/99-npu-ui.sh`, so the UI listener
comes back automatically after a reboot; the model loads on demand.

> The installers write `models/selected` for you. Files are named after the
> actual model (e.g. `Qwen3-1.7B-Q4_0.gguf`), not vague names.

### Optional: add LFM3-1.7B

```bash
bash "$HOME/npu-runtime/scripts/add-lfm3.sh"
```

Reload the page and select it in the header dropdown.

### Optional: verify the speed yourself (no root needed)

```bash
curl -s -m 120 http://127.0.0.1:8090/v1/chat/completions \
 -H "Content-Type: application/json" \
 -d '{"model":"qwen3","messages":[{"role":"user","content":"Implement a binary search tree in Python with insert, delete, and inorder traversal methods."}],"max_tokens":180,"temperature":0,"stream":false}' \
 | grep -o '"predicted_per_second":[0-9.]*\|"prompt_per_second":[0-9.]*'
```

Expected: `predicted_per_second` ≈ 39–42 (decode), `prompt_per_second` ≈ 200–380
(prefill), all on HTP0. No `su` anywhere in this path.

---

## Features

- **NPU-only inference** — all tensor ops on HTP0; HMX tensor cores enabled
- **Fast, correct attention** — `FA_SELECT=1` + `-fa on` (the corrected v73 path)
- Chat UI: AMOLED/light themes, streaming, reasoning panel, sessions/history
- **Model picker** in the header: every GGUF in `$HOME/npu-runtime/models`
  (no-root) or `/data/local/tmp/qwen-npu/models` (root); ✓ on the active one.
  Switching kills the old engine and starts the new one.
- **Thinking toggle** (Qwen3 `enable_thinking`): fast answers or chain-of-thought
- **On-demand loading**: model starts when a chat page connects, unloads when the
  page closes, with an idle watchdog as a safety net
- **Live health dot** (1 s polling)
- **Adaptive multi-query web research**: starts with your question, then runs
  derived authority-site (`site:developer.android.com …`), keyword-only and
  intent-specific queries until it has enough distinct, relevant sources —
  stopping early once the target is met. Keyless DuckDuckGo HTML + Bing,
  relevance-ranked with site hints (GitHub, NCERT, physics, Android/dev docs,
  arXiv/HuggingFace) and direct excerpts from the best pages. Default budget:
  12 results / up to 6 queries / 6 pages fetched / 900 chars per excerpt, all
  tunable with `SEARCH_TARGET_RESULTS`, `SEARCH_MAX_QUERIES`, `SEARCH_MAX_PAGES`,
  `SEARCH_EXCERPT_CHARS`, `SEARCH_CONTEXT_CHARS`. The UI shows live status
  ("Query 2/6: …", "Reading developer.android.com…") and a numbered list of
  source links. No broken reader proxy, no news-only feeds.
- Auto context compaction at 85%: lossless summary, then continues
- IDE-style code blocks with syntax colours and per-block copy
- Claude-Code-style terminal UI (`scripts/start-tui.sh`) and Pad7 SysMon app

---

## NPU flags (do not change)

```
# GGML_HEXAGON_MM_SELECT must stay UNSET  -> HMX enabled
GGML_HEXAGON_FA_SELECT=1    # corrected v73 attention path
-fa on
GGML_HEXAGON_OPPOLL=0       # OFF: no 100% spinner on the X4 prime core
NPU_CPU_MASK=0-6            # llama.cpp threads avoid cpu7 (auto-detected)
GGML_HEXAGON_OPQUEUE=32
GGML_HEXAGON_POWER_MODE=burst
--device HTP0 -ngl 99
```

`-fa off` / `MM_SELECT=1` were only needed on the old broken `npu-b1` build.

## Why not speculative decoding?

Ngram speculative decoding (including the new `ngram-cache`) does exactly what
you'd expect: acceptance grows as you stay on one topic (measured 0.15 → 0.49
over 10 same-topic prompts, mean draft length 1.8 → 4.4). It is lossless — the
target model verifies every draft token. But on HMX the verification overhead
makes it **slower**: ~32.8 t/s with spec vs **37.1 t/s** without (10 prompts, one
topic). So it is deliberately left off. Re-enable with `--spec-type ngram-cache`
only if you prefer topic-repetition speed on a different backend.

## Models

Drop any compatible GGUF into `$HOME/npu-runtime/models/` (no-root) or
`/data/local/tmp/qwen-npu/models/` (root) and pick it in the header.

- Quantization: **Q4_0** (also Q8_0 / MXFP4 / FP32). Q4_K / Q5_K / Q6_K fall back
  to CPU and are painfully slow — avoid them.
- Architecture must be supported by llama.cpp and include a chat template.
- RAM: weights + KV must stay within ~2 GB pinned. At 8K context a 1.7B Q4_0
  model uses ~1.5–1.8 GB.
- Override the download with `MODEL_URL` / `MODEL_NAME` env vars before
  `install.sh`.

**Fast mode:** `Qwen3-0.6B-Q4_0.gguf` (~365 MB) measured **78–81 t/s decode**
and 280–450 t/s prefill on HTP0 here — roughly 2× the 1.7B model — with
~1.9 GB MemAvailable instead of ~1.2 GB. Add it with:

```bash
curl -fL -o "$HOME/npu-runtime/models/Qwen3-0.6B-Q4_0.gguf" \
  https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf
curl -s -X POST http://127.0.0.1:8080/api/models/select \
  -H 'Content-Type: application/json' \
  -d '{"name":"Qwen3-0.6B-Q4_0.gguf"}'
```

Keep the 1.7B GGUF in the same folder and select it in the header whenever
you need stronger reasoning — switching is instant from the dropdown.

### Drop-in models from shared storage (`/sdcard/npu-models/`)

Both installers create a public model folder. Copy **any HTP-supported GGUF**
there (from a PC via MTP, a file manager, or `cp`) and it appears in the header
dropdown automatically — no root, no reinstall:

```bash
mkdir -p /sdcard/npu-models
# example: cp /sdcard/Download/my-model-Q4_0.gguf /sdcard/npu-models/
ls -lh /sdcard/npu-models
```

Reload the chat page, select the model, and the engine restarts on HTP0 with
the same HMX flags. Supported quants: **Q4_0, Q8_0, MXFP4, FP32**. Q4_K/Q5_K/
Q6_K fall back to CPU — avoid them. If `/sdcard` is not visible to Termux,
run `termux-setup-storage` once and grant storage access.

The app-private folder (`~/npu-runtime/models` or `/data/local/tmp/qwen-npu/models`)
still works too; both are listed in the picker.

---

## DiffuCoder-7B domain experts (8 blobs, one loaded at a time)

A full 7B Q4_0 checkpoint is ~4.6-4.8 GB and cannot fit a 2-3 GB pinned-NPU
budget, and llama.cpp's native DiffuCoder diffusion sampler is CPU-only. This
pack instead slices `apple/DiffuCoder-7B-Instruct` into **8 disjoint FFN expert
blobs** (all 28 layers, shared attention/embeddings + one channel slice each),
domain-tunes each blob on the matching `distill/seeds/<domain>.jsonl`, and
quantizes to **Q4_0**. No layers are truncated. Each blob is ~1.4 GB, so only
one is resident on HTP0 at a time and the other seven stay on UFS flash.

```bash
cd "$HOME/npu-llm"
bash scripts/install-diffucoder-experts.sh
nohup "$HOME/npu-runtime/scripts/start-ui.sh" >"$HOME/npu-runtime/ui.log" 2>&1 </dev/null &
```

Eight domains: `android`, `coding`, `english`, `linux`, `math`, `physics`,
`swe`, `systems`. Routing is **fully automatic and sticky** (lexical keywords +
the 360M embedding centroid router); the active expert stays loaded across
follow-ups and is hot-swapped when the topic changes. The model dropdown still
allows a manual override, and `GET /api/experts` reports the active domain.
Set `EXPERT_AUTO=0` if you want the old confirm-before-switch popup.

The 8 Q4_0 GGUFs are built by GitHub Actions (CPU-only, no GPU/Kaggle/root):
`.github/workflows/build-diffucoder-experts.yml` publishes release
`diffucoder-experts-v1` with the blobs and `domains.json`. Rerun that workflow
to rebuild; the installer is idempotent and skips files already on disk.

## Daily use / manual control

No-root (`$D=$HOME/npu-runtime`):

```bash
D="$HOME/npu-runtime"
nohup "$D/scripts/start-ui.sh"  >"$D/ui.log"     2>&1 </dev/null &
nohup "$D/scripts/start-npu.sh" >"$D/server.log" 2>&1 </dev/null &

curl -X POST http://127.0.0.1:8080/api/engine/start
curl -X POST http://127.0.0.1:8080/api/engine/stop
curl http://127.0.0.1:8080/api/health

"$D/scripts/ask.sh" "What is 2+2?" 256
```

Root equivalent: `su -c '/data/local/tmp/qwen-npu/scripts/start-ui.sh'` etc.

---

## Layout

```
app/server.py         chat UI + proxy, engine lifecycle API, search SSE events
app/search.py         live web search (DDG/Bing, ranking, direct page fetch)
app/static/           web UI (shows live search status + source links)
scripts/check-device.sh   non-root Hexagon/NPU compatibility check
scripts/install-noroot.sh  one-shot NO-ROOT installer (app-private storage)
scripts/install.sh    one-shot root installer (runtime + model + app + boot hook)
scripts/start-ui.sh   UI listener on :8080
scripts/start-npu.sh  llama-server on HTP0 :8090 (HMX flags)
scripts/ask.sh        one-shot llama-cli with the same HMX flags
scripts/99-npu-ui.sh  boot hook -> /data/adb/service.d
android/              fullscreen wrapper sources
android/sysmon/       Pad7 SysMon app sources
tui/                  terminal UI
distill/              datasets, generators, training and GGUF export
.github/workflows/    APK builds and CPU LoRA training
```

## Troubleshooting

- **Engine stays red:** no-root check `cat "$HOME/npu-runtime/server.log"`; root
  check `su -c 'cat /data/local/tmp/qwen-npu/server.log'`. Confirm
  `models/selected` points at an existing `.gguf`.
- **Garbage answers / `inf`:** the runtime is too old. Re-run the installer;
  check `llama-server --version` shows build **12905+**.
- **Non-root permission denied:** don't run binaries from `/data/local/tmp` —
  it is `noexec` for apps. Use `~/npu-runtime` via `install-noroot.sh`.
- **Switching models fails:** check `server.log` for `couldn't bind HTTP server
  socket`; POST `/api/engine/stop` then retry.
- **Speed degraded:** close heavy apps — RAM pressure evicts pinned NPU weights.
- **Search shows no results:** check internet; DDG is primary, Bing is fallback.
- **UI not there after reboot:** re-run `install.sh` to restore the boot hook.

## Reproducibility

Both `install.sh` and `install-noroot.sh` fetch the exact same upstream archive:

```
https://github.com/ggml-org/llama.cpp/releases/download/b12905/llama-b12905-bin-android-arm64-snapdragon.tar.gz
```

That archive contains `llama-server`, `libggml-hexagon.so` and
`libggml-htp-v73.so`. No local build or Qualcomm SDK required. Override the
version with `LLAMA_BUILD=b12905 bash scripts/install-noroot.sh` (or
`install.sh`) if you want a newer upstream build. To redo from scratch:

```bash
# no root
rm -rf "$HOME/npu-runtime"
cd "$HOME/npu-llm" && git fetch origin && git checkout -B LATEST origin/LATEST
bash scripts/install-noroot.sh

# with root
sudo su
rm -rf /data/local/tmp/qwen-npu
cd /data/local/tmp/qwen-npu-llm && git fetch origin && git checkout -B LATEST origin/LATEST
bash scripts/install.sh
```

---

MIT licensed.
