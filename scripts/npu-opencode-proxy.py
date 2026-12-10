#!/data/data/com.termux/files/usr/bin/python3
"""Resident Hexagon NPU proxy for OpenCode (fast path).

OpenCode provider baseURL points here (default http://127.0.0.1:8090/v1).
One llama-server (HTP0/HMX, Hexagon v73) is kept resident across requests
and unloaded only after NPU_IDLE_TIMEOUT seconds idle (default 300, 0 =
never), so OpenCode steps reuse the slot KV prefix cache instead of paying
model load + full re-prefill on every step. The upstream process is pinned
to a single little core (NPU_CPU_PIN, default "0") via taskset: tensor math
runs on the NPU, and GGML_HEXAGON_OPPOLL=1 polling (busy-spin removed when
idle, verified) stays on that one A520 core, off the prime/perf cores.

Streaming: upstream is called with stream=True and reasoning/tool deltas are
forwarded downstream live, so OpenCode shows thinking as it is generated.
Answer content is held back only until it is known not to be a qwensearch
marker (or the stream ends); a detected marker suppresses the content,
runs qwensearch, appends the evidence, and re-asks within the same
downstream stream. Native tool_calls are forwarded live untouched.

Lossless compaction: messages are never summarized and never truncated
mid-string. If the history does not fit the context, oldest whole messages
are evicted verbatim to an append-only JSONL archive and a short manifest
system message records where they went. A cheap char-estimate gate skips
per-message /tokenize calls entirely when the history is clearly in budget.
"""
import json, os, re, shutil, signal, subprocess, sys, threading, time
import urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOME = os.path.expanduser("~")
NPU_DIR = os.environ.get("NPU_DIR", os.path.join(HOME, "npu-runtime"))
MODEL = os.environ.get("NPU_MODEL", os.path.join(NPU_DIR, "models", "LFM3-1.7B-QAD-Q4_0.gguf"))
CTX = int(os.environ.get("NPU_CTX", "32768"))
# Automated compaction targets (softly) this retained-history size via
# whole-message verbatim eviction (see lossless_compact), leaving the rest
# of the window free for one uncapped reply + thinking. Single messages and
# the current prompt are always kept whole, however large: no hard caps on
# context, thinking, or output tokens anywhere in this proxy.
PROMPT_BUDGET = int(os.environ.get("NPU_PROMPT_BUDGET", "8192"))
BATCH = os.environ.get("NPU_BATCH", "512")
UBATCH = os.environ.get("NPU_UBATCH", "512")
THREADS = os.environ.get("NPU_THREADS", "")
PROXY_PORT = int(os.environ.get("NPU_PROXY_PORT", "8090"))
UP_PORT = int(os.environ.get("NPU_UPSTREAM_PORT", "18090"))
UP = f"http://127.0.0.1:{UP_PORT}"
ARCHIVE = os.environ.get("NPU_ARCHIVE", os.path.join(NPU_DIR, "compaction-archive.jsonl"))
QWEN_BIN = os.environ.get("QWENSEARCH_BIN", os.path.join(NPU_DIR, "bin", "qwensearch"))
MAX_ROUNDS = int(os.environ.get("QWENSEARCH_MAX_ROUNDS", "3"))
IDLE_TIMEOUT = int(os.environ.get("NPU_IDLE_TIMEOUT", "300"))
# Single-core pin for the upstream process ("" / "off" disables).
CPU_PIN = os.environ.get("NPU_CPU_PIN", "0").strip()
# Under a single-core pin, extra ggml threads only time-share that core
# (measured identical at t=1 vs t=4 pinned), so default to 1 when pinned.
if not THREADS:
    THREADS = "1" if (CPU_PIN and CPU_PIN.lower() != "off") else "4"
CACHE_REUSE = os.environ.get("NPU_CACHE_REUSE", "").strip()
# Soft preference only (flexible-cap): no numeric budget, never cut thinking
# or answers mid-write. Brevity yields to correctness whenever they conflict.
THINKING_INSTRUCTION = (
    "Reasoning style: prefer the shortest pinpoint reasoning that is still "
    "correct - terse shorthand fragments, symbols and arrows; do not restate "
    "the prompt, narrate a plan, or re-check settled facts. Go straight to "
    "the key fact or step and decide. This is a preference, never a limit: "
    "expand thinking freely whenever a task genuinely needs more to be "
    "correct, and never cut reasoning short to save tokens. Final answer: "
    "shortest correct form, code/commands verbatim, no filler or repetition."
)
SEARCH_INSTRUCTION = (
    "You have a web search tool. When a question needs current or external "
    "facts you do not reliably know, reply with exactly this and nothing else: "
    "<tool_call><function=Search><parameter=query>SEARCH QUERY</parameter>"
    "</function></tool_call> . Otherwise answer normally. "
    "Never invent search results or URLs."
)
MARKER_RE = re.compile(
    r"<tool_call>\s*<function=Search>\s*<parameter=query>(.*?)</parameter>",
    re.S | re.I)
REASONING_FIELDS = ("reasoning_content", "reasoning", "reasoning_text")
LOCK = threading.Lock()
_child = [None]
_last_used = [0.0]
_busy = [False]
MODEL_ID = "lfm3-1.7b-q4_0"


def log(*a):
    print("[npu-proxy]", *a, file=sys.stderr, flush=True)


def _touch():
    _last_used[0] = time.time()


def upstream_env():
    env = dict(os.environ)
    env.pop("GGML_HEXAGON_MM_SELECT", None)  # unset = HMX tensor cores on
    env["LD_LIBRARY_PATH"] = os.path.join(NPU_DIR, "lib") + ":/vendor/lib64"
    env["ADSP_LIBRARY_PATH"] = os.path.join(NPU_DIR, "lib")
    env["GGML_HEXAGON_FA_SELECT"] = "1"
    # Polling removes the per-batch DSP wait (measured ~2x long-context
    # decode). The spinner only runs during inference; pinned to CPU0 via
    # taskset below it never pegs the prime/perf cores. NPU_OPPOLL=0 opts out.
    env["GGML_HEXAGON_OPPOLL"] = os.environ.get("NPU_OPPOLL", "1")
    env["GGML_HEXAGON_OPQUEUE"] = "32"
    env["GGML_HEXAGON_POWER_MODE"] = "burst"
    return env


def _upstream_healthy(timeout=3):
    try:
        with urllib.request.urlopen(UP + "/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def spawn_upstream():
    cmd = [os.path.join(NPU_DIR, "bin", "llama-server"), "-m", MODEL,
           "--device", "HTP0", "-ngl", "99", "-t", THREADS, "-fa", "on",
           "-c", str(CTX), "-b", BATCH, "-ub", UBATCH, "-np", "1",
           "--host", "127.0.0.1", "--port", str(UP_PORT),
           "--jinja", "--reasoning-format", "deepseek", "--no-webui"]
    if CACHE_REUSE:
        cmd += ["--cache-reuse", CACHE_REUSE]
    if CPU_PIN and CPU_PIN.lower() != "off":
        taskset = "/data/data/com.termux/files/usr/bin/taskset"
        if not os.path.exists(taskset):
            taskset = shutil.which("taskset") or ""
        if taskset:
            cmd = [taskset, "-c", CPU_PIN] + cmd
    t0 = time.time()
    lf = open(os.path.join(NPU_DIR, "proxy-upstream.log"), "ab")
    p = subprocess.Popen(cmd, cwd=NPU_DIR, env=upstream_env(),
                         stdout=lf, stderr=lf, start_new_session=True)
    _child[0] = p
    deadline = time.time() + 120
    while time.time() < deadline:
        if p.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={p.returncode}")
        if _upstream_healthy():
            _touch()
            log(f"upstream ready in {time.time()-t0:.1f}s "
                f"(pin={CPU_PIN or 'off'}, oppoll={os.environ.get('NPU_OPPOLL','1')})")
            return p
        time.sleep(0.5)
    raise RuntimeError("llama-server did not become healthy in 120s")


def kill_upstream():
    p = _child[0]
    _child[0] = None
    if not p:
        return
    try:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=8)
    except Exception as e:
        log("kill upstream failed:", e)


def ensure_upstream():
    """Resident upstream: reuse if alive+healthy, else (re)spawn."""
    p = _child[0]
    if p is not None and p.poll() is None and _upstream_healthy(timeout=2):
        _touch()
        return p
    if p is not None:
        log("upstream stale/dead, respawning")
        kill_upstream()
    return spawn_upstream()


def _idle_reaper():
    while True:
        time.sleep(5)
        if IDLE_TIMEOUT <= 0 or not _child[0] or _busy[0]:
            continue
        if time.time() - _last_used[0] > IDLE_TIMEOUT:
            with LOCK:
                if (_child[0] and not _busy[0]
                        and time.time() - _last_used[0] > IDLE_TIMEOUT):
                    log(f"idle >{IDLE_TIMEOUT}s: unloading upstream")
                    kill_upstream()


def _prewarm():
    try:
        with LOCK:
            if _busy[0]:
                return
            _busy[0] = True
            try:
                ensure_upstream()
                log("prewarm done (upstream resident)")
            finally:
                _busy[0] = False
    except Exception as e:
        log("prewarm failed (will retry on first request):", repr(e))


def http_json(url, payload, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "ignore") or "{}")


def count_tokens(text):
    try:
        return len(http_json(UP + "/tokenize", {"content": text}, timeout=60).get("tokens", []))
    except Exception:
        return max(1, len(text) // 3)


def msg_text(m):
    c = m.get("content", "")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(p.get("text", "") for p in c
                         if isinstance(p, dict) and p.get("type") == "text")
    return ""


def lossless_compact(messages):
    """Automated, lossless compaction run before every dispatch.

    Keeps retained history <= PROMPT_BUDGET tokens by evicting oldest whole
    messages verbatim to the archive (never summarized, never truncated
    mid-string, leading system messages and the final message always kept
    whole). The freed window is left for the reply + thinking: generations
    are never max_tokens-capped by this proxy, only by the physical window.
    """
    if len(messages) <= 1:
        return messages
    budget = max(1024, min(PROMPT_BUDGET, CTX - 2048))
    texts = [msg_text(m) for m in messages]
    # Cheap gate: ~2 chars/token overestimates English/code token counts, so
    # if even that fits comfortably in 70% of budget, skip real tokenizing.
    est = sum(max(1, len(t) // 2) + 8 for t in texts)
    if est <= int(budget * 0.7):
        return messages
    costs = [count_tokens(t) + 8 for t in texts]
    total = sum(costs)
    if total <= budget:
        return messages
    head = 0
    while head < len(messages) and messages[head].get("role") == "system":
        head += 1
    evicted, kept, kept_cost = [], [], sum(costs[:head])
    # Always keep the final message whole, however large.
    tail_cost = costs[-1]
    idx = list(range(head, len(messages) - 1))
    running = kept_cost + tail_cost
    drop = set()
    for i in idx:
        if running + costs[i] <= budget:
            kept.append(messages[i]); running += costs[i]
        else:
            drop.add(i); evicted.append(messages[i])
    if not evicted:
        return messages
    try:
        with open(ARCHIVE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "evicted": evicted}, ensure_ascii=False) + "\n")
    except Exception as e:
        log("archive write failed:", e)
    manifest = {"role": "system", "content":
                f"[compaction] {len(evicted)} earlier message(s) were moved verbatim "
                f"(lossless, whole-message, never summarized or truncated) to {ARCHIVE} "
                f"to fit the {CTX}-token context. Full text is preserved there; "
                "continue from the remaining context."}
    out = messages[:head] + [manifest] + kept + [messages[-1]]
    log(f"compacted: evicted {len(evicted)} whole message(s) -> {ARCHIVE}")
    return out


def qwensearch(query):
    try:
        r = subprocess.run(["bash", QWEN_BIN, query, "--num", "5", "--text"],
                           capture_output=True, text=True, timeout=120)
        out = (r.stdout or "").strip()
        return out[:4500] if out else f"(qwensearch returned no results, rc={r.returncode})"
    except Exception as e:
        return f"(qwensearch failed: {e})"


def build_payload(messages, client_body, stream):
    payload = {"messages": messages, "stream": stream}
    for k in ("temperature", "top_p", "min_p", "top_k", "max_tokens", "tools",
              "tool_choice", "parallel_tool_calls", "presence_penalty",
              "frequency_penalty", "repeat_penalty", "stop", "seed",
              "chat_template_kwargs", "reasoning_effort"):
        if k in client_body and client_body[k] is not None:
            payload[k] = client_body[k]
    if stream and client_body.get("stream_options") is not None:
        payload["stream_options"] = client_body["stream_options"]
    if "repeat_penalty" not in payload:
        # Default anti-rambling penalty: decode speed is bandwidth-bound, so
        # the win is fewer wasted thinking tokens, not faster tokens.
        try:
            payload["repeat_penalty"] = float(os.environ.get("NPU_REPEAT_PENALTY", "1.12"))
        except ValueError:
            pass
    return payload


def upstream_chat(messages, client_body):
    return http_json(UP + "/v1/chat/completions",
                     build_payload(messages, client_body, False))


def clean_text(text):
    text = MARKER_RE.sub("", text or "")
    # Any leftover whole marker block, then stray marker tags in any order.
    text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S | re.I)
    text = re.sub(r"</?(?:tool_call|function|parameter)(?:=query)?[^>]*>", "", text)
    return text.strip()


def prepare_messages(body):
    """Returns (messages, effective_body) with proxy instructions applied."""
    messages = [dict(m) for m in body.get("messages", [])]
    eff_body = body
    thinking_mode = os.environ.get("NPU_THINKING", "concise").lower()
    if thinking_mode == "off":
        # Zero thinking tokens: direct answers only (fastest wall-clock).
        eff_body = dict(body)
        kwargs = dict(body.get("chat_template_kwargs") or {})
        kwargs["enable_thinking"] = False
        eff_body["chat_template_kwargs"] = kwargs
    elif thinking_mode == "concise":
        messages = [{"role": "system", "content": THINKING_INSTRUCTION}] + messages
    if os.environ.get("QWENSEARCH_IN_PROXY", "1") != "0":
        messages = ([{"role": "system", "content": SEARCH_INSTRUCTION}] +
                    [m for m in messages if not (
                        m.get("role") == "system" and "web search tool" in msg_text(m))])
    return messages, eff_body


def dispatch_chat(body):
    """Non-streaming path. Returns (openai_json_dict, final_text_or_None)."""
    messages, eff_body = prepare_messages(body)
    messages = lossless_compact(messages)
    resp = upstream_chat(messages, eff_body)
    for _ in range(MAX_ROUNDS):
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        if msg.get("tool_calls"):
            return resp, None  # native tools: OpenCode executes them
        text = msg.get("content") or ""
        m = MARKER_RE.search(text)
        if not m:
            return resp, clean_text(text)
        query = m.group(1).strip()[:200]
        log(f"qwensearch round: {query!r}")
        evidence = qwensearch(query)
        messages = messages + [
            {"role": "assistant", "content": text.strip()},
            {"role": "system", "content":
             f"Search results for {query!r} (cite the source URLs):\n{evidence}"},
        ]
        messages = lossless_compact(messages)
        resp = upstream_chat(messages, eff_body)
    # Rounds exhausted while the model still emitted a marker: one forced
    # final round telling it to answer from the evidence already gathered.
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    if not msg.get("tool_calls") and MARKER_RE.search(msg.get("content") or ""):
        messages = messages + [
            {"role": "assistant", "content": (msg.get("content") or "").strip()},
            {"role": "system", "content":
             "Search limit reached. Do not emit another search marker; "
             "answer now from the search evidence already in this conversation."},
        ]
        messages = lossless_compact(messages)
        resp = upstream_chat(messages, eff_body)
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
    if msg.get("tool_calls"):
        return resp, None
    return resp, clean_text(msg.get("content") or "")


class _ClientGone(Exception):
    pass


def _chunk_from(template, delta, finish=None):
    return {"id": template.get("id") or "chatcmpl-npu",
            "object": "chat.completion.chunk",
            "created": template.get("created") or int(time.time()),
            "model": template.get("model") or MODEL_ID,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def dispatch_stream(handler, body):
    """Streaming path: forward reasoning/tool deltas live from upstream.

    Content is buffered only until it is clearly not a qwensearch marker
    (then it streams live too). On a marker the buffered content is dropped,
    evidence is appended, and the next upstream round continues the same
    downstream SSE stream. Raises only before headers are sent (caller
    turns that into a 502); after headers, errors end the stream cleanly.
    """
    messages, eff_body = prepare_messages(body)
    messages = lossless_compact(messages)
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler._headers_sent = True
    handler.close_connection = True

    def emit(obj):
        try:
            handler.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
            handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError) as e:
            raise _ClientGone() from e

    def emit_done():
        handler.wfile.write(b"data: [DONE]\n\n")
        handler.wfile.flush()

    t0 = time.time()
    rounds_left = MAX_ROUNDS
    forced_final = False
    while True:
        payload = build_payload(messages, eff_body, True)
        req = urllib.request.Request(
            UP + "/v1/chat/completions", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        accumulated = ""
        buffered = ""
        flushed = False
        saw_tool_calls = False
        template = {}
        usage_chunk = None
        finish_reason = None
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                while True:
                    raw = resp.readline()
                    if not raw:
                        break
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except Exception:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        usage_chunk = chunk
                        continue
                    template = chunk
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]

                    reasoning_delta = {k: delta[k] for k in REASONING_FIELDS
                                       if delta.get(k)}
                    if reasoning_delta:
                        emit(_chunk_from(chunk, reasoning_delta))

                    rest = {k: v for k, v in delta.items()
                            if k not in REASONING_FIELDS}
                    content = rest.get("content") or ""
                    if isinstance(content, list):
                        content = "".join(
                            p.get("text", "") for p in content
                            if isinstance(p, dict))
                    if isinstance(content, str) and content:
                        accumulated += content
                        if flushed or saw_tool_calls:
                            emit(_chunk_from(chunk, {"content": content}))
                        else:
                            buffered += content
                            s = buffered.lstrip().lower()
                            maybe_marker = bool(s) and (
                                "<tool_call>".startswith(s) or s.startswith("<tool_call>"))
                            if len(buffered) >= 32 and not maybe_marker:
                                emit(_chunk_from(chunk, {"content": buffered}))
                                buffered = ""
                                flushed = True
                    if rest.get("tool_calls"):
                        saw_tool_calls = True
                        if buffered:
                            emit(_chunk_from(chunk, {"content": buffered}))
                            buffered = ""
                            flushed = True
                        td = {"tool_calls": rest["tool_calls"]}
                        if rest.get("role"):
                            td = {"role": rest["role"], **td}
                        emit(_chunk_from(chunk, td))
                    elif rest.get("role") and not content and not reasoning_delta:
                        emit(_chunk_from(chunk, {"role": rest["role"]}))
        except _ClientGone:
            log("client disconnected mid-stream (upstream slot freed on close)")
            return
        _touch()

        # End of one upstream round.
        if saw_tool_calls:
            if buffered:
                emit(_chunk_from(template, {"content": buffered}))
                buffered = ""
            emit(_chunk_from(template, {}, finish_reason or "tool_calls"))
            if usage_chunk is not None:
                emit(usage_chunk)
            emit_done()
            log(f"stream done (tool_calls) in {time.time()-t0:.1f}s")
            return

        m = MARKER_RE.search(accumulated)
        if m and (rounds_left > 0 or not forced_final):
            if flushed:
                log("warning: search marker arrived after content already streamed")
            if rounds_left > 0:
                rounds_left -= 1
                query = m.group(1).strip()[:200]
                log(f"qwensearch round: {query!r}")
                evidence = qwensearch(query)
                follow = {"role": "system", "content":
                          f"Search results for {query!r} (cite the source URLs):\n{evidence}"}
            else:
                forced_final = True
                log("search rounds exhausted: forcing final answer round")
                follow = {"role": "system", "content":
                          "Search limit reached. Do not emit another search marker; "
                          "answer now from the search evidence already in this conversation."}
            messages = messages + [
                {"role": "assistant", "content": accumulated.strip()},
                follow,
            ]
            messages = lossless_compact(messages)
            continue

        if buffered:
            emit(_chunk_from(template,
                             {"content": clean_text(buffered) if not flushed else buffered}))
            buffered = ""
        emit(_chunk_from(template, {}, finish_reason or "stop"))
        if usage_chunk is not None:
            emit(usage_chunk)
        emit_done()
        log(f"stream done in {time.time()-t0:.1f}s")
        return


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/health", "/v1/health", "/"):
            p = _child[0]
            warm = bool(p is not None and p.poll() is None)
            return self._send_json(200, {"status": "ok", "model": MODEL_ID,
                                         "ctx": CTX, "resident": warm,
                                         "idle_timeout": IDLE_TIMEOUT,
                                         "cpu_pin": CPU_PIN})
        if self.path.startswith("/v1/models"):
            return self._send_json(200, {"object": "list", "data": [
                {"id": MODEL_ID, "object": "model", "created": int(time.time()),
                 "owned_by": "hexagon-npu"}]})
        return self._send_json(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        if path not in ("/v1/chat/completions", "/chat/completions",
                        "/v1/completions", "/completions"):
            return self._send_json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8", "ignore") or "{}")
        except Exception as e:
            return self._send_json(400, {"error": str(e)})
        self._headers_sent = False
        if "messages" in body:
            try:
                _roles = {}
                for _m in body.get("messages") or []:
                    _r = _m.get("role", "?")
                    _roles[_r] = _roles.get(_r, 0) + len(msg_text(_m))
                _tools = body.get("tools") or []
                _tnames = [((_t.get("function") or {}).get("name") or _t.get("name") or "?")
                           for _t in _tools]
                log(f"request: msgs={len(body.get('messages') or [])} "
                    f"chars={_roles} tools={len(_tools)} "
                    f"toolchars={len(json.dumps(_tools))} stream={bool(body.get('stream'))} "
                    f"toolnames={_tnames}")
            except Exception:
                pass
        with LOCK:
            _busy[0] = True
            try:
                ensure_upstream()
                if path.endswith("completions") and "messages" not in body:
                    # legacy completions: plain pass-through, no tool loop
                    resp = http_json(UP + "/v1/completions", body)
                    _touch()
                    return self._send_json(200, resp)
                if body.get("stream"):
                    dispatch_stream(self, body)
                    _touch()
                    return
                resp, final_text = dispatch_chat(body)
                if final_text is not None:
                    ch = (resp.get("choices") or [{}])[0]
                    (ch.get("message") or {})["content"] = final_text
                _touch()
                return self._send_json(200, resp)
            except Exception as e:
                log("request failed:", repr(e))
                if getattr(self, "_headers_sent", False):
                    return
                try:
                    return self._send_json(502, {"error": {"message": str(e)}})
                except Exception:
                    return
            finally:
                _busy[0] = False


def _stop(signum=None, frame=None):
    kill_upstream()
    sys.exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    srv = ThreadingHTTPServer(("127.0.0.1", PROXY_PORT), Handler)
    print(f"[npu-proxy] listening http://127.0.0.1:{PROXY_PORT}/v1 "
          f"model={MODEL_ID} ctx={CTX} (resident HTP0/HMX upstream, "
          f"idle unload {IDLE_TIMEOUT}s, cpu pin {CPU_PIN or 'off'}, "
          f"oppoll {os.environ.get('NPU_OPPOLL','1')}, live streaming)",
          file=sys.stderr, flush=True)
    threading.Thread(target=_idle_reaper, daemon=True).start()
    if os.environ.get("NPU_PREWARM", "1") != "0":
        threading.Thread(target=_prewarm, daemon=True).start()
    srv.serve_forever()
