# OpenCode on the Hexagon NPU (LFM3-1.7B, resident + streaming)

No WebUI in this path. OpenCode talks to a tiny local proxy; **one**
llama-server stays resident on HTP0/HMX and is reused across requests
(unloaded after `NPU_IDLE_TIMEOUT` seconds idle, default 300).

## Wiring

- Global OpenCode config `~/.config/opencode/opencode.json` defines provider
  `npu` (`@opencode/ai/providers/openai-compatible`, baseURL
  `http://127.0.0.1:8090/v1`, `headerTimeout 1800000`, `chunkTimeout false`)
  with model `lfm3-1.7b-q4_0` (context/output 32768, tools on,
  `compatibility.reasoningField: "reasoning_content"` so streamed thinking
  lands in OpenCode's thinking section). `scripts/setup-opencode-npu.sh`
  writes all of this (merge + backup), plus `session.thinking: "show"` in
  `~/.config/opencode/cli.json`, the qwensearch plugin, proxy start, and a
  smoke test. Audit anytime with `bash scripts/setup-opencode-npu.sh --check`.
- `scripts/npu-opencode-proxy.py` listens on :8090 and keeps one upstream
  `llama-server` on :18090, **pinned to CPU0** (`taskset -c 0`, `-t 1`),
  prewarmed at proxy startup, unloaded after idle timeout. Tensor math is
  100% on HTP0/HMX; the pinned A520 only dispatches/polls.
- After a reboot or Termux kill, run
  `sh ~/npu-runtime/scripts/start-opencode-npu.sh` once (no boot hook
  without root; Termux:Boot works if wanted).
- Do **not** run `scripts/start-npu.sh` / `start-npu-vl.sh` at the same
  time — they bind :8090 directly with a resident llama-server.

Upstream command + env (the fast flags):

```
taskset -c 0 llama-server -m LFM3-1.7B-QAD-Q4_0.gguf \
  --device HTP0 -ngl 99 -t 1 -fa on -c 32768 -b 512 -ub 512 -np 1 \
  --host 127.0.0.1 --port 18090 --jinja --reasoning-format deepseek --no-webui
GGML_HEXAGON_MM_SELECT unset (= HMX)   GGML_HEXAGON_FA_SELECT=1
GGML_HEXAGON_OPPOLL=1                  GGML_HEXAGON_OPQUEUE=32
GGML_HEXAGON_POWER_MODE=burst
```

Measured on Xiaomi Pad 7 (5,353-token prompt): resident repeat **1.5 s**
(4 tokens re-prefilled via slot prefix cache) vs 26.1 s cold; OPPOLL=1
long-context decode 16.3 → 33.6 t/s with **0.00 s idle CPU** pinned on
CPU0; CPU0 pin itself is free (231 vs 229 t/s prefill, `-t 1` vs `-t 4`).
Rejected after measuring: `-b/-ub 1024` (228 vs 230 t/s), q8_0 KV
(prefill 230 → 99 t/s), `--cache-reuse` (no effect on divergent prefixes).

## Streaming (why thinking is visible now)

Upstream is called with `stream: true`; reasoning and native tool-call
deltas are forwarded to OpenCode **live**, so the thinking block animates
during generation (first reasoning chunk ~0.4 s on a warm small prompt vs
nothing-until-the-end under the old buffered design). Answer content is
held only until it is known not to be a qwensearch marker (32-char guard),
then streams live. Usage chunks are forwarded, so OpenCode token counts
are real. Non-streaming clients keep the old JSON path.

## Lossless compaction

Before every dispatch the proxy compacts retained history to
`NPU_PROMPT_BUDGET` tokens (default 8192) by evicting oldest whole
messages verbatim to `~/npu-runtime/compaction-archive.jsonl` — never
summarized, never truncated mid-string; leading system messages and the
latest message are always kept whole, and a manifest message records where
evicted text went. The rest of the 32K window stays free for the single
reply: generations are not max_tokens-capped by this proxy (thinking
tokens included), only by the physical window. A char-estimate gate skips
per-message `/tokenize` calls entirely when history is clearly in budget.

## qwensearch (web search for the LFM)

Two linked paths, both using `scripts/qwensearch.sh`
(`~/npu-runtime/bin/qwensearch`, invoked via bash — its env shebang does
not resolve on Android):

1. Native OpenCode tool: plugin
   `~/.config/opencode/plugins/qwensearch` registers a `qwensearch` tool
   (installed by the setup script; also listed in `opencode.json` plugins).
2. Proxy marker loop: the proxy injects a short system instruction; if the
   model replies with
   `<tool_call><function=Search><parameter=query>…</parameter></function></tool_call>`,
   the proxy runs qwensearch, appends the evidence, and re-asks inside the
   same stream (max `QWENSEARCH_MAX_ROUNDS`, default 3, then one forced
   answer round — marker tags never leak downstream).
   Disable with `QWENSEARCH_IN_PROXY=0`.

Keys (optional, in `~/npu-runtime/search.env`, mode 600):
`LANGSEARCH_API_KEY` gives real web ranking; without keys qwensearch falls
back to Google News RSS/Bing and still works. `GOOGLE_CSE_API_KEY` +
`GOOGLE_CSE_ID` take precedence when set.

## Tunables (proxy env)

| Env | Default | Meaning |
|---|---|---|
| `NPU_IDLE_TIMEOUT` | `300` | idle seconds before unloading upstream (`0` = never) |
| `NPU_CPU_PIN` | `0` | `taskset -c` pin (`off` disables) |
| `NPU_OPPOLL` | `1` | `GGML_HEXAGON_OPPOLL` |
| `NPU_THREADS` | `1` pinned / `4` unpinned | llama-server `-t` |
| `NPU_CTX` | `32768` | upstream context |
| `NPU_PROMPT_BUDGET` | `8192` | compaction retained-history budget |
| `NPU_THINKING` | `concise` | `concise` instruction \| `off` (zero thinking tokens) |
| `NPU_PREWARM` | `1` | spawn upstream at proxy startup |
| `NPU_MODEL` | `…/models/LFM3-1.7B-QAD-Q4_0.gguf` | GGUF path for the upstream |

## Sources

- OpenCode Termux install (apt repo, stable channel, verified v2.5.1):
  https://github.com/bd-loser/opencode-bionic
  (`curl -fsSL https://raw.githubusercontent.com/bd-loser/opencode-bionic/main/repo-setup.sh | bash`)
- Providers (custom OpenAI-compatible provider shape): https://opencode.ai/docs/providers/
- Models (`reasoningField`, limits, capabilities): https://opencode.ai/docs/models/
- CLI settings (`session.thinking`): https://opencode.ai/docs/cli/config/
- Model catalog: https://models.dev
- llama.cpp b12905 Snapdragon runtime: https://github.com/ggml-org/llama.cpp/releases/tag/b12905
- Model file: https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF

## Troubleshooting

- **Retry / unable to access URL** — proxy not running (connection refused
  on :8090); the model still lists from static config. Start it (above).
- **Slow first step only** — expected: OpenCode's system+tools prefill
  (~5–8k tokens) on a cold slot; no tokens exist during prefill. Later
  steps should reach first token in ~0.5–0.8 s via prefix reuse. If every
  step re-prefills, check `proxy-upstream.log` for upstream restarts.
- **Logs** — `~/npu-runtime/proxy.log` (per-request shape: message chars by
  role, tool count/chars/names, stream timings, compaction, search rounds),
  `~/npu-runtime/proxy-upstream.log` (slot prompt-eval/tg),
  `~/.local/share/opencode/log/opencode.log` (OpenCode server).
