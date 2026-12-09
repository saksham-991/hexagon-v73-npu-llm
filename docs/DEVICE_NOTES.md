# Device engineering notes — Qualcomm Hexagon v73+ (tested on Xiaomi Pad 7 / SM7675 / uke)

Nothing below is Xiaomi-specific: the requirements are a public `libcdsprpc.so`,
an unsigned cDSP PD shell, a compatible HTP kernel and ~2 GB free RAM. The
bundled llama.cpp runtime includes HTP skels for v73/v75/v79/v81/v85, so the
same install works on other Snapdragon devices with a v73-or-newer Hexagon.

## Hardware

- SoC: Snapdragon 7+ Gen 3 (SM7675), Hexagon **v73**, 4x HVX, 1x HMX, 4 MB VTCM
- RAM: 8 GB (device reports 7.5 GB); Android uses ~5-6 GB, leaving ~1.6-2 GB free
- NPU access: FastRPC `/dev/adsprpc-smd`, vendor libs `/vendor/lib64/libQnnHtp*.so`,
  skel dir `/vendor/lib/rfsa/adsp`; unsigned PD (domain 3) works with the bundled
  `libggml-htp-v73.so`, no signing required

## Op-level failures found (and why previous attempts were gibberish)

On older `npu-b1` builds, `test-backend-ops -b HTP0` showed `MUL_MAT` and
`FLASH_ATTN_EXT` returning `inf` on v73, so `GGML_HEXAGON_MM_SELECT=1` and `-fa off`
were used as a workaround (correct, but HVX-only: ~32 t/s decode, ~60 t/s prefill).

**Resolved with upstream b12905+** (commits `ca123ba7` HMX act/weight scaling fix and
`ceefd16d` HMX FA sink fix). HMX now works on v73 with `GGML_HEXAGON_FA_SELECT=1`
and `-fa on`; `GGML_HEXAGON_MM_SELECT` must stay unset. Verified correct on
math/code prompts: ~38-40 t/s decode, ~156-263 t/s prefill, HTP0 only.

## Performance (measured on-device)

Rows marked "old HVX workaround build" are historical (`npu-b1`). Current
default is LFM3-1.7B-Frontier Q8_0 on b12905 with HMX.

| Model | pp (t/s) | tg (t/s) | backend | device | notes |
| --- | --- | --- | --- | --- | --- |
| Llama-3.2-1B Q4_0 | 82.3 | 32.3 | llama-bench | HTP0 | old HVX workaround build |
| Qwen3-1.7B Q4_0 | 49-53 | 21-24 | llama-cli | HTP0 | old HVX workaround build |
| LFM-3-Coder-Claude-Distill-Q4_0 (1.7B) | **156-263** | **38-40** | llama-server | HTP0 | b12905, HMX + FA_SELECT=1 |
| Qwen3-1.7B Q4_0 | ~250 | ~40 | llama-server | HTP0 | b12905, HMX, 16K ctx |
| LFM3-1.7B-Frontier Q8_0 | **~582-621** | **~26** | llama-server | HTP0 | b12905, HMX, 16K ctx, OPPOLL=0 |

Prefill saturates near 620 t/s across `-b 256..1024`; decode is bandwidth
bound (1.8 GB Q8_0 weights x 26 t/s is ~47 GB/s of the 60 GB/s LPDDR5X
ceiling). OPPOLL=1 adds ~0.9 t/s decode and pegs one core. KV q8_0 does not
help. Engine footprint at 16K context: 2471 MB (MemAvailable delta).

## RAM math

Weights are pinned in shared DDR through RPCMEM (not swappable):

- Qwen3-1.7B Q4_0: 1.06 GB weights; KV f16 ≈ 112 KiB/token (28 layers, 8 KV heads,
  head_dim 128) → 4K context ≈ 448 MiB; host buffers ~0.25 GB → **~1.5-1.7 GB peak**.
- Phi-4-mini 3.8B Q4_0: 2.33 GB weights; KV ≈ 96 KiB/token (32 layers, 8 KV heads,
  head_dim 96) → 4K ≈ 384 MiB → **~2.9 GB pinned**. With ~1.6 GB free this OOMs; observed
  system crash. Hence 1.7B student.

Batch sizes `-b 256 -ub 256` and `-np 1` keep compute buffers and KV slots small.

## NPU session window

Each FastRPC session has ~3.5 GB of 32-bit VA space. The backend dynamically maps/unmaps
weight buffers per batch. Staying under ~2.5 GB total (weights + KV + compute) avoids
mapping pressure on v73.

## Runtime env (mandatory)

```
LD_LIBRARY_PATH=/data/local/tmp/qwen-npu/lib:/vendor/lib64
ADSP_LIBRARY_PATH=/data/local/tmp/qwen-npu/lib
GGML_HEXAGON_FA_SELECT=1
GGML_HEXAGON_OPPOLL=0 GGML_HEXAGON_OPQUEUE=32  # 0 = no 100% spinner on cpu7/X4
GGML_HEXAGON_POWER_MODE=burst
# GGML_HEXAGON_MM_SELECT must stay UNSET so HMX stays enabled
llama-server ... --device HTP0 -ngl 99 -t 4 -fa on -c 8192 -b 256 -ub 256 -np 1 --jinja
```

`--device HTP0` pins all tensor ops to the Hexagon; OpenCL/GPU and CPU tensor math are
never selected.

## Search

`app/search.py` fetches **DuckDuckGo HTML** server-side (keyless) as the primary general
web engine, with **Bing** as a second engine and DDG instant answers / Wikipedia as
fallbacks. Results are relevance-ranked against the query with domain hints for GitHub,
NCERT, physics, Android/dev docs and arXiv/HuggingFace, and top pages are read directly
for excerpts. The old `r.jina.ai` reader proxy is gone — it now returns 403 and made
every search fail silently. Google News was deliberately not used: it hides ordinary
web results (GitHub, physics, NCERT). The UI receives live `search_status` SSE events
("Searching DuckDuckGo…", "Reading developer.android.com…", "Found N live web results")
and renders numbered source links with domains. Results are injected as a dated system
message and cited as [n].

## Context compaction

Trigger: estimated tokens > `COMPACT_AT` (env; default `CTX // 2`, i.e.
8192 at the default 16K context — this section previously said 85% of
4096, from an older 4K configuration). The same NPU model summarizes older
history into a handoff file (paths, commands, versions, errors, symptoms,
root causes, fixes, decisions, open questions, latest state); the chat
continues from the summary plus recent turns, and the UI exposes it. This
is lossy condensation, not lossless compression: a verbatim guard
re-appends numbers/paths the summarizer dropped, and if summarization
fails a truncated-history fallback is used instead. KV size stays bounded;
information does not survive indefinitely.

## Running without root (verified)

`libcdsprpc.so` is listed in `/vendor/etc/public.libraries.txt`, so an
unprivileged app can dlopen it. A normal Termux process (`u0_aNNN`,
`untrusted_app`) can load `libggml-hexagon.so` / `libggml-htp-v73.so` from its
own private directory and reach the **unsigned cDSP protection domain**
(`fastrpc_shell_unsigned_3`, domain 3) directly. No `su`, no Magisk, no custom
skel signing required.

Requirements / findings:

- `/data/local/tmp` is **noexec** for apps — binaries there fail with
  `Permission denied`. Copy `bin/` and `lib/` into app-private storage
  (`$HOME/npu-runtime`) and execute from there.
- `MODELS_DIR` env var makes `app/server.py` fully relocatable; `ENGINE_DIR` is
  derived from it, so `scripts/start-npu.sh` / `start-ui.sh` work from any path.
- Measured as non-root (Qwen3-1.7B-Q4_0, HMX): **217-228 t/s prefill,
  39-42 t/s decode**, HTP0 only — same as root.
- CPU while generating: with `GGML_HEXAGON_OPPOLL=1` `dspqueue_read` is polled
  non-blockingly and burns ~100 ticks/s (one full core). The scheduler parks
  that spinner on cpu7 — the Cortex-X4 prime on SM7675 — which is why the prime
  core looked hammered. It is now **off by default** (~10 ticks/s, ~10% of one
  core) at a cost of ~3 t/s decode (~37 t/s). `start-npu.sh` additionally pins
  llama.cpp threads off the highest-capacity core via `taskset` (mask `0-6`
  here; override with `NPU_CPU_MASK`). The CPU work is polling/control/
  tokenization, **not tensor math** — the NPU still does all matrix ops (a CPU
  could never sustain 200+ t/s prefill).
- Without root there is no `/data/adb/service.d` boot hook; paste the two
  `nohup` start commands after each reboot, or use Termux:Boot.
- `/sdcard/npu-models/` is created by both installers as a user-drop model
  folder. `server.py` scans `MODELS_DIR` plus `DROP_MODELS_DIR` and sends
  absolute paths for shared-storage models; `start-npu.sh` accepts absolute
  paths in `models/selected`, so any Q4_0/Q8_0/MXFP4/FP32 GGUF dropped there
  gets the same HMX/HTP0 acceleration without root or reinstall.

## Gotchas

- Missing `ADSP_LIBRARY_PATH` → skel load fails, backend won't start.
- Q4_K/Q5_K GGUFs fall back to CPU; use Q4_0 only.
- Chrome can reach Termux loopback servers directly (`127.0.0.1`).
- The UI/proxy is stdlib-only Python; no pip installs on device.

## APK wrapper findings (2026-11-15)

- Bundling the NPU runtime inside an APK fails at three layers:
  1. `libggml-opencl.so` needs `libOpenCL.so` (vendor-only) unless the stub is bundled.
  2. `libggml.so` references `ggml_backend_opencl_reg`; deleting the backend leaves an
     undefined symbol, so the OpenCL backend cannot simply be removed from the prebuilt package.
  3. `ggml-hexagon` dlopens `libcdsprpc.so` (FastRPC), which needs 10+ vendor/system libs
     (`libhidlbase`, `libhardware`, `libutils`, `libcutils`, `libdmabufheap`, `libvmmem`,
     `vendor.qti.hardware.dsp@1.0`, ...) that the app namespace cannot resolve.
- Conclusion: the reliable design is the **wrapper**: root `setsid` starts llama-server and the
  Python UI in Termux's namespace (where `/vendor/lib64` is visible), and the APK is a fullscreen
  WebView to `127.0.0.1:8080`.
- Stable signing is required for data (model) persistence across updates. The keystore is stored
  as the `signing` release asset and fetched by CI.
- Prompt effects are large at 1.2B: a system prompt mentioning "exact commands" caused the model
  to hallucinate sysfs/Hexagon commands for simple greetings. Neutral prompt fixes it.
- Syntax highlighter placeholder bug: digit-based placeholders were re-tokenized by the number
  highlighter; placeholders are now letter-encoded.
