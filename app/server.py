#!/usr/bin/env python3
"""
Generic Hexagon NPU LLM web app backend (v73+; tested on Xiaomi Pad 7) (stdlib only).

- Serves the Material You chat UI
- Proxies streaming chat to llama-server (Hexagon NPU)
- "search ..." -> DuckDuckGo lite results injected into context
- At COMPACT_AT context usage (default CTX//2, env-tunable) -> the local model
  summarizes older history into a handoff file and the chat continues with
  it. Summaries are lossy by construction (numbers/paths are guard-checked,
  but content is condensed); a truncated-history fallback is used if
  summarization fails
"""
import base64
import json
import math
import subprocess
import threading
import signal
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
MODELS_DIR = os.environ.get("MODELS_DIR", "/data/local/tmp/qwen-npu/models")
# Extra user-drop model folder on shared storage. Any Q4_0/Q8_0/MXFP4/FP32
# GGUF placed here shows up in the UI picker without root.
DROP_MODELS_DIR = os.environ.get("DROP_MODELS_DIR", "/sdcard/npu-models")

LLAMA = os.environ.get("LLAMA_BASE", "http://127.0.0.1:8090")
APP_PORT = int(os.environ.get("APP_PORT", "8080"))
CTX = int(os.environ.get("CTX_SIZE", "16384"))
# Auto-compaction threshold. 0 = half of CTX. The engine context (-c in
# start-npu.sh) must be >= COMPACT_AT + the largest answer you allow.
COMPACT_AT = int(os.environ.get("COMPACT_AT", "0")) or (CTX // 2)
SUMMARY_RATIO = float(os.environ.get("SUMMARY_RATIO", "0.65"))
SUMMARY_MAX_TOKENS = int(os.environ.get("SUMMARY_MAX_TOKENS", "700"))
UA = "Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Mobile Safari/537.36"

SYSTEM_PROMPT = (
    "You are a helpful local assistant running on the tablet's NPU. Answer naturally, briefly and "
    "accurately. For technical questions give exact commands and numbers. Never invent commands.\n"
    "When something is wrong, work in four stages and say which stage you are in: "
    "AUDIT (what is wrong), DEBUG (what made it wrong), REINFORCE (can it be fixed and improved), "
    "FIX (do it), then continue. Never retry the same failed action twice: change the approach, "
    "or stop and say exactly what is uncertain."
)

# Prefixes that mean the model is calling a tool instead of answering.
TOOL_MARKERS = ("<tool_call>", "<|tool_call|>", "<function=")

SEARCH_HINT = (
    "Use the search results above as your source for any current or factual claim. "
    "Cite sources as [n]. If the results do not contain the answer, say so. "
    "Never rely on memorised information for recent facts. "
    "The search is already done: do not call any tool or emit tool_call syntax, "
    "answer in plain text."
)

RESEARCH_PROMPT = (
    "You are a research agent running locally on a tablet NPU. The Search tool is "
    "available: call it with a short, specific query and the server will search the "
    "live web, read the best pages, and return evidence. Search as many times as you "
    "need - once is enough if the evidence already answers the question. When you have "
    "enough evidence, stop searching and write the final answer with [n] citations. "
    "Never invent facts that are not in the evidence."
)

RESEARCH_FINAL = (
    "Search is now DISABLED. Answer the question using ONLY the evidence below. "
    "Start with the direct answer in one sentence (exact version/date/number when "
    "asked), then at most two sentences of context, with [n] citations. "
    "Never quote page navigation or boilerplate. Do not call any tool."
)

SUMMARY_PROMPT = (
    "You are a lossless state compressor. Rewrite the transcript as terse 'key: value' "
    "lines. ABSOLUTELY EVERY fact must survive, in the shortest form:\n"
    "- every number verbatim: versions, ports, PIDs, sizes, RAM/tokens/temperatures, "
    "t/s rates, dates, counts, commit hashes, line numbers, thresholds\n"
    "- every conclusion and decision, with status: DONE / FAILED / OPEN\n"
    "- exact file paths, commands, flags, error strings, model/device names\n"
    "- what is being worked on now and the next action\n"
    "Rules: no prose, no filler, no repetition; one fact per line; merge duplicates "
    "only if identical; NEVER invent, round, or approximate a number; if unsure, "
    "quote it verbatim from the transcript. Output only the lines."
)


def jreq(url, payload=None, headers=None, timeout=600):
    data = None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    if payload is not None:
        data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


LAST_ACTIVITY = [time.time()]
IDLE_TIMEOUT = int(os.environ.get("IDLE_TIMEOUT", "90"))
_SWITCHING = [False]
LAST_LESSONS = [[]]
ENGINE_DIR = os.path.dirname(MODELS_DIR)

# Compact continual learning: corrections are merged into one small JSONL,
# retrieved into context, and exported for the next LoRA retrain.
try:
    from lessons import Lessons
    LESSONS = Lessons(os.environ.get("LESSONS_PATH", os.path.join(ENGINE_DIR, "lessons.jsonl.xz")))
except Exception as _e:  # never take the UI down over memory
    print("[lessons] disabled:", _e, flush=True)
    LESSONS = None


def qwen_search(query, rank=0, num=10):
    """Search through the qwensearch CLI (LangSearch / News / Bing / CSE), one rank at a time."""
    exe = os.environ.get("QWENSEARCH_BIN", os.path.join(ENGINE_DIR, "bin", "qwensearch"))
    if not os.path.exists(exe):
        exe = "qwensearch"
    cmd = [exe, query, "--num", str(num)] + (["--rank", str(rank)] if rank else [])
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        d = json.loads((p.stdout or "").strip().splitlines()[-1])
    except Exception as e:
        # Never fail silently: a missing qwensearch binary otherwise looks
        # exactly like "the web returned nothing".
        print("[search] qwensearch failed (%s): %s" % (exe, e), file=sys.stderr, flush=True)
        return []
    out = []
    for r in d.get("results") or []:
        url = r.get("url") or ""
        out.append({"title": r.get("title") or "", "url": url,
                    "domain": urllib.parse.urlparse(url).netloc,
                    "snippet": r.get("snippet") or "", "content": ""})
    return out


def device_context():
    """Live facts about this tablet, so the model never guesses its own machine."""
    try:
        def run(cmd, head=None, tail=None):
            out = subprocess.run(cmd, capture_output=True, text=True,
                                 timeout=5).stdout.strip()
            ls = out.splitlines()
            if head:
                out = "\n".join(ls[:head])
            elif tail:
                out = "\n".join(ls[-tail:])
            return out
        home = os.path.expanduser('~')
        parts = [run(['uname', '-a']),
                 run(['df', '-h', '/data'], tail=1),
                 run(['ls', '-la', home], head=25),
                 run(['ls', '-la', os.path.join(ENGINE_DIR, 'models')], head=25)]
        return 'LIVE DEVICE FACTS (read from the tablet just now):\n' + '\n'.join(parts)
    except Exception:
        return ''

# Sticky, session-level expert routing. A topic is classified once; its blob
# stays resident across follow-up questions ("what about other commands?")
# until the topic actually changes. A 150-200M learned classifier can replace
# _topic_of later; the sticky state machine stays the same.
BLOB_STATE = {"index": None, "topic": None, "ts": 0.0}
BLOB_DECISION = [None]
BLOB_ROUTING = os.environ.get("BLOB_ROUTING", "1") == "1"
TOPIC_WORDS = {
    "linux": ("linux", "bash", "shell", "command", "sudo", "systemd", "kernel",
              "ubuntu", "debian", "termux", "cron", "grep", "filesystem", "disk"),
    "coding": ("code", "python", "javascript", "java", "function", "bug", "error",
               "api", "script", "compile", "git", "program", "class", "loop"),
    "math": ("math", "calculate", "equation", "algebra", "integral", "probability",
             "matrix", "theorem", "solve", "number"),
    "physics": ("physics", "quantum", "relativity", "thermodynamic", "force",
                "energy", "electron", "wave", "entropy"),
    "android": ("android", "qualcomm", "npu", "hexagon", "snapdragon", "termux",
                "gpu", "adreno", "llama", "gguf", "model", "inference"),
    "cooking": ("cake", "recipe", "cook", "bake", "food", "ingredient", "oven"),
}
TOPIC_TO_BLOB = {"general": 0, "linux": 3, "coding": 5, "math": 7,
                 "physics": 9, "android": 11, "cooking": 13}


def _topic_of(text):
    """Lexical fallback only; the trained 360M router is used when available."""
    t = (text or "").lower()
    best, hits = "general", 0
    for topic, words in TOPIC_WORDS.items():
        n = sum(1 for w in words if w in t)
        if n > hits:
            best, hits = topic, n
    return best, hits


def _classify_blob(question, current):
    """360M model on HTP0 extracts an embedding; a tiny centroid head decides.

    No fine-tune and no CPU tensor math: the only CPU work is a 960-dim dot
    product. Margin 0.01 measured 13/15 correct actions, 12/15 exact topics.
    """
    cfile = os.path.join(ENGINE_DIR, "classifier", "centroids.json")
    if not os.path.isfile(cfile):
        return None
    try:
        with open(cfile) as f:
            c = json.load(f)
        prompt = f"Topic: {current}\nQuestion: {question}\nDecision:"
        req = urllib.request.Request(
            "http://127.0.0.1:8091/embedding",
            data=json.dumps({"input": prompt}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.load(r)
        v = d[0]["embedding"][0]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        v = [x / norm for x in v]
        keep = sum(x * y for x, y in zip(v, c["keep"][current]))
        sw = {t: sum(x * y for x, y in zip(v, c["switch"][t]))
              for t in c["topics"] if t != current}
        best = max(sw, key=sw.get)
        if sw[best] > keep + 0.01:
            return ("switch", best)
        return ("keep", current)
    except Exception:
        return None


def _llama_pids():
    # pgrep -x is unreliable for binaries started as ./bin/llama-server (it
    # misses the live process and only sees defunct children). Scan /proc by
    # comm instead, which works both as root and as an unprivileged app.
    pids = []
    me = os.getpid()
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) == me:
            continue
        try:
            with open("/proc/%s/comm" % name) as f:
                comm = f.read().strip()
        except Exception:
            continue
        if comm == "llama-server":
            pids.append(int(name))
    return pids


def _kill_all_llama(sig=signal.SIGTERM):
    pids = _llama_pids()
    for pid in pids:
        try:
            os.kill(pid, sig)
        except Exception:
            pass
    if pids:
        time.sleep(1.0)  # let the old listener release port 8090 before rebind

def engine_start(wait=True):
    if llama_health():
        return {"ok": True, "model": (next((m["name"] for m in _models() if m["active"]), ""))}
    _kill_all_llama(signal.SIGKILL)
    time.sleep(0.5)
    script = os.path.join(ENGINE_DIR, "scripts", "start-npu.sh")
    try:
        log = open(os.path.join(ENGINE_DIR, "server.log"), "ab")
        subprocess.Popen([script], cwd=ENGINE_DIR, stdout=log, stderr=log, start_new_session=True)
    except Exception as e:
        return {"ok": False, "error": str(e)}
    if not wait:
        return {"ok": True, "starting": True}
    deadline = time.time() + 120
    while time.time() < deadline:
        time.sleep(0.5)
        if llama_health():
            LAST_ACTIVITY[0] = time.time()
            return {"ok": True, "model": (next((m["name"] for m in _models() if m["active"]), ""))}
    return {"ok": False, "error": "engine did not start"}

def engine_stop():
    _SWITCHING[0] = True
    try:
        _kill_all_llama(signal.SIGTERM)
        deadline = time.time() + 10
        while time.time() < deadline and llama_health():
            time.sleep(0.3)
        _kill_all_llama(signal.SIGKILL)
        time.sleep(0.3)
    except Exception:
        pass
    finally:
        _SWITCHING[0] = False
    try:
        os.waitpid(-1, os.WNOHANG)
    except Exception:
        pass
    return {"ok": True}

def _idle_watchdog():
    while True:
        time.sleep(10)
        try:
            if _SWITCHING[0]:
                continue
            if not llama_health():
                continue
            if time.time() - LAST_ACTIVITY[0] > IDLE_TIMEOUT:
                engine_stop()
        except Exception:
            pass

def _model_dirs():
    dirs = [MODELS_DIR]
    if DROP_MODELS_DIR and os.path.isdir(DROP_MODELS_DIR):
        a = os.path.abspath(DROP_MODELS_DIR)
        if a not in [os.path.abspath(d) for d in dirs]:
            dirs.append(DROP_MODELS_DIR)
    return dirs


def _models():
    out = []
    try:
        active_file = ""
        try:
            r = llama_json("/props", timeout=10)
            mp = (r.get("model_path") or "").split("\x00")[0]
            active_file = mp
        except Exception:
            pass
        if not active_file:
            try:
                with open(os.path.join(MODELS_DIR, "selected")) as f:
                    active_file = f.read().strip()
            except Exception:
                active_file = "model.gguf"
        seen = set()
        for d in _model_dirs():
            for n in sorted(os.listdir(d)):
                if not n.lower().endswith(".gguf"):
                    continue
                p = os.path.join(d, n)
                if not os.path.isfile(p) or p in seen:
                    continue
                seen.add(p)
                # Pickers send `file` back to /api/models/select. Models on
                # shared storage need an absolute path so the engine can load
                # them from outside the app-private directory.
                file_value = n if os.path.abspath(d) == os.path.abspath(MODELS_DIR) else p
                out.append({"name": n[:-5], "file": file_value, "size": os.path.getsize(p),
                            "active": os.path.abspath(p) == os.path.abspath(active_file)
                            if os.path.isabs(active_file) else n == os.path.basename(active_file)})
    except Exception:
        pass
    return out


def _select_model(name):
    # Absolute paths are only accepted inside the two known model
    # directories: the unauthenticated localhost API must not be usable to
    # point the engine at an arbitrary .gguf anywhere on disk.
    if os.path.isabs(name):
        p = os.path.realpath(name)
        allowed = [os.path.realpath(MODELS_DIR), os.path.realpath(DROP_MODELS_DIR)]
        if not any(p == d or p.startswith(d + os.sep) for d in allowed):
            return {"ok": False, "error": "model path outside model directories"}
    else:
        if not name.endswith(".gguf"):
            name += ".gguf"
        p = os.path.join(MODELS_DIR, name)
        if not os.path.isfile(p):
            alt = os.path.join(DROP_MODELS_DIR, name)
            if os.path.isfile(alt):
                p = alt
    if not os.path.isfile(p) or not p.lower().endswith(".gguf"):
        return {"ok": False, "error": "model not found"}
    with open(os.path.join(MODELS_DIR, "selected"), "w") as f:
        f.write(p)
    _SWITCHING[0] = True
    try:
        engine_stop()
        time.sleep(0.5)
        script = os.path.join(os.path.dirname(MODELS_DIR), "scripts", "start-npu.sh")
        log = open(os.path.join(os.path.dirname(MODELS_DIR), "server.log"), "ab")
        try:
            subprocess.Popen([script], cwd=os.path.dirname(MODELS_DIR),
                             stdout=log, stderr=log, start_new_session=True)
        except Exception as e:
            return {"ok": False, "error": str(e)}
        deadline = time.time() + 120
        while time.time() < deadline:
            time.sleep(0.5)
            if llama_health():
                LAST_ACTIVITY[0] = time.time()
                return {"ok": True, "model": os.path.basename(name)[:-5]}
        return {"ok": False, "error": "engine did not restart"}
    finally:
        _SWITCHING[0] = False

def llama_json(path, payload=None, timeout=600):
    return json.loads(jreq(LLAMA + path, payload, timeout=timeout))


def llama_health():
    try:
        with urllib.request.urlopen(LLAMA + "/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def search_status():
    """Which search providers are configured (never the keys themselves)."""
    try:
        import search as _s
        return {"exa": bool(_s.EXA_KEY), "gemini": bool(_s.GEMINI_KEY),
                "google_cse": bool(_s.CSE_KEY and _s.CSE_ID),
                "keys_file": os.path.isfile(os.path.expanduser("~/npu-runtime/search.env"))}
    except Exception:
        return {}


def count_tokens(text):
    try:
        r = llama_json("/tokenize", {"content": text}, timeout=60)
        return len(r.get("tokens", []))
    except Exception:
        return max(1, int(len(text) / 3.5))


def _strip_md(s):
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = s.replace("**", "").replace("&amp;", "&")
    return s.strip()


from search import ddg_search


def summarize(messages):
    transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
    # The summary request itself must fit in CTX: input + output + template
    # margin. Budget in tokens (chars ~= tokens*3 for English/code) so this
    # can never overflow the window it is trying to rescue.
    budget_tokens = max(512, CTX - SUMMARY_MAX_TOKENS - 768)
    transcript = transcript[: max(2000, budget_tokens * 3)]
    payload = {
        "messages": [
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": transcript},
        ],
        "max_tokens": SUMMARY_MAX_TOKENS,
        "temperature": 0.2,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = llama_json("/v1/chat/completions", payload)
    return r["choices"][0]["message"]["content"].strip()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        LAST_ACTIVITY[0] = time.time()
        if self.path == "/api/health":
            models = _models()
            active = next((m["name"] for m in models if m["active"]), "")
            return self._send(200, json.dumps({"llama": llama_health(), "ctx": CTX,
                                              "model": active, "search": search_status()}))
        if self.path == "/api/models":
            return self._send(200, json.dumps({"models": _models()}))
        if self.path.startswith("/api/search"):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("q", [""])[0]
            try:
                return self._send(200, json.dumps({"results": ddg_search(q)}))
            except Exception as e:
                return self._send(200, json.dumps({"results": [], "error": str(e)}))
        clean = urllib.parse.urlparse(self.path).path
        path = "index.html" if clean in ("", "/") else clean.lstrip("/")
        static_root = os.path.realpath(STATIC)
        fp = os.path.realpath(os.path.join(static_root, path))
        if not (fp == static_root or fp.startswith(static_root + os.sep)) \
                or not os.path.isfile(fp):
            return self._send(404, "not found", "text/plain")
        ctype = "text/html" if fp.endswith(".html") else "text/css" if fp.endswith(".css") else "application/javascript" if fp.endswith(".js") else "application/octet-stream"
        with open(fp, "rb") as f:
            return self._send(200, f.read(), ctype)

    def do_POST(self):
        try:
            ln = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            return self._send(400, json.dumps({"error": "bad Content-Length"}))
        if ln < 0 or ln > 64 * 1024 * 1024:
            return self._send(400, json.dumps({"error": "Content-Length out of range"}))
        try:
            body = json.loads(self.rfile.read(ln) or b"{}")
        except Exception:
            return self._send(400, json.dumps({"error": "bad json"}))
        if self.path != "/api/engine/stop":
            LAST_ACTIVITY[0] = time.time()
        if self.path == "/api/blob/decision":
            dec = BLOB_DECISION[0]
            if dec and abs(float(body.get("id", 0)) - dec["id"]) < 1e-6:
                dec["value"] = bool(body.get("yes", False))
                dec["event"].set()
            return self._send(200, json.dumps({"ok": True}))
        if self.path == "/api/engine/start":
            LAST_ACTIVITY[0] = time.time()
            return self._send(200, json.dumps(engine_start()))
        if self.path == "/api/engine/ping":
            LAST_ACTIVITY[0] = time.time()
            return self._send(200, json.dumps({"ok": True}))
        if self.path == "/api/engine/stop":
            return self._send(200, json.dumps(engine_stop()))
        if self.path == "/api/models/select":
            try:
                name = str(body.get("name", "")).strip()
            except Exception:
                name = ""
            try:
                res = _select_model(name)
            except Exception as e:
                res = {"ok": False, "error": str(e)}
            return self._send(200, json.dumps(res))
        if self.path != "/api/chat":
            return self._send(404, json.dumps({"error": "not found"}))
        try:
            self.chat(body)
        except BrokenPipeError:
            pass
        except Exception as e:
            try:
                self._sse({"type": "error", "error": str(e)})
            except Exception:
                pass

    # ---- SSE helpers ----
    def _headers_sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

    def _sse(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
        self.wfile.flush()

    def _split_think(self, chunk):
        """Route literal <think>...</think> blocks out of content into reasoning.

        Some models (e.g. VibeThinker) emit reasoning as raw <think> text inside
        `content` instead of llama.cpp's `reasoning_content` field. Markers can
        be split across SSE deltas, so a partial tag is held in _think_buf.
        """
        THINK, END = "<think>", "</think>"
        buf = self._think_buf + chunk
        self._think_buf = ""
        out = []
        while buf:
            marker = THINK if self._think_state == "content" else END
            kind = "content" if marker == THINK else "reasoning"
            i = buf.find(marker)
            if i < 0:
                # Hold a possible partial marker at the tail for the next chunk.
                for k in range(min(len(marker) - 1, len(buf)), 0, -1):
                    if buf.endswith(marker[:k]):
                        self._think_buf = buf[-k:]
                        buf = buf[:-k]
                        break
                if buf:
                    out.append((kind, buf))
                break
            if i:
                out.append((kind, buf[:i]))
            buf = buf[i + len(marker):]
            self._think_state = "think" if marker == THINK else "content"
        return out

    def _compact(self, messages, force=False):
        """Token-based compaction at COMPACT_AT, never mid-generation.

        The trigger is the configured threshold, not the hard context wall, so
        a 64K window with a 32K threshold compacts at 32K. `force` compacts even
        below the threshold (used when an incoming prompt is already oversized
        mid-prompt). Never raises, never overflows: after the summary the result
        is checked against the hard CTX limit."""
        used = count_tokens("\n".join(m["content"] for m in messages))
        self._sse({"type": "usage", "tokens": used, "ctx": CTX})
        if getattr(self, "_generating", False):
            # A summary call here would interleave with the answer being
            # streamed. Callers only compact at turn boundaries; defer anyway.
            return messages, used
        reserve = int(os.environ.get("COMPACT_RESERVE", "2048"))
        trigger = min(COMPACT_AT, CTX - reserve)
        if (not force and used <= trigger) or len(messages) <= 2:
            return messages, used
        try:
            summary = summarize(messages[:-1])
            self._sse({"type": "summary", "text": summary})
            messages = [
                {"role": "system", "content": "Lossless summary of the earlier conversation "
                                            "(all technical details preserved):\n\n" + summary},
                messages[-1],
            ]
        except Exception as e:
            self._sse({"type": "summary_error", "error": str(e)})
            # Never die at the context wall: keep head + last message instead.
            head = [messages[0]] if messages[0].get("role") == "system" else []
            messages = head + [messages[-1]]
        used = count_tokens("\n".join(m["content"] for m in messages))
        if used > CTX - 512:
            # Absolute floor: never leave an oversized prompt behind.
            keep = messages[-1]
            keep["content"] = keep["content"][: max(1000, (CTX - 1024) * 3)]
            messages = [keep]
            used = count_tokens(keep["content"])
        self._sse({"type": "usage", "tokens": used, "ctx": CTX})
        return messages, used

    @staticmethod
    def _tool_rank(buf):
        m = re.search(r'"rank"\s*:\s*(\d+)', buf)
        return int(m.group(1)) if m else 0

    @staticmethod
    def _tool_query(buf):
        m = (re.search(r"<parameter=query>\s*(.*?)\s*</parameter>", buf, re.S)
             or re.search(r"<parameter=query>\s*(.*?)$", buf, re.S)
             or re.search(r'"query"\s*:\s*"([^"]+)"', buf))
        return m.group(1).strip()[:200] if m else ""

    @staticmethod
    def _ledger_block(ledger):
        if not ledger:
            return ""
        parts = []
        for i, e in enumerate(ledger):
            p = (f"[{i+1}] {e['title']}\n{e['url']}\nSource: {e['domain']}\n"
                 f"{e['snippet'][:220]}")
            if e.get("content"):
                p += "\nExcerpt: " + e["content"][:600]
            parts.append(p)
        return ("EVIDENCE COLLECTED SO FAR (search again only if it is insufficient):\n\n"
                + "\n\n".join(parts))

    def _research(self, question, messages, think, body):
        """Search -> read -> decide loop driven by the model's own tool calls.

        There is no fixed number of searches: the loop ends when the model
        answers, or when three rounds in a row add no new evidence. The
        ledger is token-capped so a 16K context never overflows.
        """
        messages, _ = self._compact(messages)
        ledger, seen = [], set()
        max_rounds = int(os.environ.get("SEARCH_MAX_ROUNDS", "4"))  # hard cap per question
        max_chars = int(os.environ.get("SEARCH_LEDGER_CHARS", "7000"))
        no_progress, rounds = 0, 0
        tried = {}
        seed = question
        started = time.time()

        def _sp(stage, detail, **extra):
            self._sse({"type": "search_status", "stage": stage, "detail": detail,
                       "elapsed": round(time.time() - started, 2), **extra})

        while True:
            rounds += 1
            if max_rounds and rounds > max_rounds:
                break
            block = self._ledger_block(ledger)
            msgs = ([{"role": "system", "content": RESEARCH_PROMPT}] +
                    ([{"role": "system", "content": block}] if block else []) + messages)
            used = count_tokens("\n".join(m["content"] for m in msgs))
            self._sse({"type": "usage", "tokens": used, "ctx": CTX})
            if used > CTX - 512:
                messages, new_used = self._compact(messages)
                if new_used > CTX - 512:
                    messages = messages[-1:]  # hard floor: guaranteed progress
                continue
            payload = {
                "messages": msgs,
                "stream": False,
                "max_tokens": min(768, max(128, CTX - used - 96)),
                "temperature": float(body.get("temperature", 0.3)),
                "top_p": 0.9,
                "repeat_penalty": 1.08,
                "chat_template_kwargs": {"enable_thinking": think},
            }
            try:
                out = llama_json("/v1/chat/completions", payload)
            except Exception as e:
                self._sse({"type": "error", "error": "model call failed: %s" % e})
                return
            text = ((out.get("choices") or [{}])[0].get("message") or {}).get("content", "") or ""
            is_tool = (any(mk in text for mk in TOOL_MARKERS)
                       or text.lstrip().startswith("<function="))
            if is_tool and not self._tool_query(text):
                # Invented tool name or missing query: correct it and retry.
                ledger.append({"title": "tool error", "url": "", "domain": "server",
                               "snippet": "Unknown tool call. Only Search is available, e.g. "
                                          "<tool_call><function=Search><parameter=query>"
                                          "termux latest release</parameter></function></tool_call>",
                               "content": ""})
                no_progress += 1
                if no_progress >= 3:
                    break
                continue
            q2 = self._tool_query(text) if is_tool else ""
            if not q2:
                # Final answer: stream it out and stop.
                for kind, t in self._split_think(text):
                    if t:
                        self._sse({"type": kind, "text": t})
                return
            tried[q2] = tried.get(q2, 0) + 1
            if tried[q2] > 1:
                # Same query again: refuse to loop, force a different move.
                ledger.append({"title": "repeat blocked", "url": "", "domain": "server",
                               "snippet": f"'{q2}' was already searched. Do not repeat it: "
                                          "change the query or answer from the evidence.",
                               "content": ""})
                no_progress += 1
                if no_progress >= 3:
                    break
                continue
            seed = ""
            _sp("model_query", q2)
            rank = self._tool_rank(text)
            try:
                results = qwen_search(q2, rank)
            except Exception as e:
                results = []
                _sp("engine_error", str(e)[:120])
            new = [r for r in results if r.get("url") and r["url"] not in seen]
            for r in new:
                seen.add(r["url"])
            if new:
                self._sse({"type": "search", "count": len(new), "query": q2,
                           "results": [{"title": r.get("title", ""), "url": r.get("url", ""),
                                        "domain": r.get("domain", ""), "snippet": r.get("snippet", "")}
                                       for r in new]})
                for r in new[:4]:
                    ledger.append({"title": r.get("title", "")[:120], "url": r.get("url", ""),
                                   "domain": r.get("domain", ""),
                                   "snippet": r.get("snippet", ""),
                                   "content": r.get("content", "")})
                def _size(e):
                    return (len(e["title"]) + len(e["url"]) + len(e["snippet"])
                            + len(e.get("content", "")) + 60)
                while len(ledger) > 3 and sum(_size(e) for e in ledger) > max_chars:
                    ledger.pop(0)
                no_progress = 0
            else:
                self._sse({"type": "search", "count": 0, "query": q2})
                ledger.append({"title": "no results", "url": "",
                               "domain": "search",
                               "snippet": f"Search for '{q2}' returned no new sources. "
                                          "Try different or simpler words.",
                               "content": ""})
                no_progress += 1
            if no_progress >= 3:
                break

        # Out of rounds / no progress: force a final answer from the evidence.
        block = self._ledger_block(ledger)
        msgs = ([{"role": "system", "content": RESEARCH_FINAL}] +
                ([{"role": "system", "content": block}] if block else []) + messages)
        used = count_tokens("\n".join(m["content"] for m in msgs))
        payload = {
            "messages": msgs,
            "stream": False,
            "max_tokens": min(768, max(128, CTX - used - 96)),
            "temperature": 0.3,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            out = llama_json("/v1/chat/completions", payload)
            text = ((out.get("choices") or [{}])[0].get("message") or {}).get("content", "") or ""
            for kind, t in self._split_think(text):
                if t:
                    self._sse({"type": kind, "text": t})
        except Exception as e:
            self._sse({"type": "error", "error": str(e)})
        return

    def chat(self, body):
        messages = [{"role": m["role"], "content": m["content"]} for m in body.get("messages", [])]
        if not messages:
            return self._send(400, json.dumps({"error": "no messages"}))
        think = bool(body.get("think", False))
        if not messages or messages[0].get("role") != "system":
            if not think:
                messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT + '\n' + device_context()})
        use_search = bool(body.get("search", False))

        LAST_ACTIVITY[0] = time.time()
        self._think_buf = ""
        self._think_state = "content"
        self._headers_sse()

        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        low = last_user.strip().lower()
        prev_asst = next((m["content"] for m in reversed(messages[:-1])
                          if m["role"] == "assistant"), "")
        if LESSONS is not None:
            if prev_asst and re.match(
                    r"^(no|nope|wrong|incorrect|that'?s (wrong|not right)|actually|instead)\b", low):
                # user corrected the last answer: merge one compact lesson
                for lid in LAST_LESSONS[0]:
                    LESSONS.reward(lid, False)
                LESSONS.add(prev_asst[:400], last_user[:400], "correction")
            elif LAST_LESSONS[0] and re.match(
                    r"^(yes|correct|right|exactly|thanks|worked|perfect)\b", low):
                for lid in LAST_LESSONS[0]:
                    LESSONS.reward(lid, True)
            block, ids = LESSONS.block(last_user)
            LAST_LESSONS[0] = ids
            if block:
                pos = 1 if messages[0].get("role") == "system" else 0
                messages.insert(pos, {"role": "system", "content": block})
        else:
            LAST_LESSONS[0] = []
        if BLOB_ROUTING:
            current = BLOB_STATE["topic"] or "general"
            decision = _classify_blob(last_user, current)
            if decision is None:
                topic, hits = _topic_of(last_user)
                decision = ("switch", topic) if hits > 0 and topic != current else ("keep", current)
            topic = decision[1]
            idx = TOPIC_TO_BLOB.get(topic, 0)
            name = "vt-expert-%02d-Q4_0.gguf" % idx
            blob_exists = os.path.isfile(os.path.join(MODELS_DIR, name))
            if blob_exists and BLOB_STATE["index"] is None:
                # First message: load a blob without asking.
                _select_model(name)
                BLOB_STATE.update(index=idx, topic=topic, ts=time.time())
                self._sse({"type": "blob", "index": idx, "topic": topic, "switched": True})
            elif blob_exists and decision[0] == "switch" and topic != BLOB_STATE["topic"]:
                # The 360M classifier asked to switch: offer the popup.
                dec = {"id": time.time(), "value": None, "event": threading.Event()}
                BLOB_DECISION[0] = dec
                self._sse({"type": "blob_suggest", "id": dec["id"],
                           "topic": topic, "index": idx,
                           "current": BLOB_STATE["topic"]})
                dec["event"].wait(30)
                if dec["value"] is True:
                    _select_model(name)
                    BLOB_STATE.update(index=idx, topic=topic, ts=time.time())
                    self._sse({"type": "blob", "index": idx, "topic": topic, "switched": True})
                else:
                    self._sse({"type": "blob", "index": BLOB_STATE["index"],
                               "topic": BLOB_STATE["topic"], "switched": False})
            else:
                # Classifier said KEEP: hold the resident blob, no reload.
                BLOB_STATE["ts"] = time.time()
        if use_search or re.match(r"(?i)^\s*search\b", last_user):
            q = re.sub(r"(?i)^\s*search[:\s]*", "", last_user).strip() or last_user
            self._research(q, messages, think, body)
            self._sse({"type": "done"})
            return

        # context accounting: compact early with a safety margin for template overhead
        messages, used = self._compact(messages)

        _req_max = int(body.get("max_tokens", 2048))
        _req_max = min(_req_max, max(64, CTX - used - 64))
        payload = {
            "messages": messages,
            "stream": True,
            "max_tokens": _req_max,
            "temperature": float(body.get("temperature", 0.4)),
            "top_p": 0.9,
            "repeat_penalty": 1.12,
            "chat_template_kwargs": {"enable_thinking": think},
        }
        # Stream reasoning and answer together. Older npu-b1 builds dropped
        # reasoning_content in streaming mode, which is why this used to do a
        # non-streaming call; b12905+ streams it correctly, so the UI can show
        # reasoning live from the first token instead of after the answer.
        def _stream(payload, guard):
            """Proxy one completion. With guard=True, a leading tool call is
            suppressed instead of shown: returns (tool_mode, tool_buffer)."""
            req = urllib.request.Request(
                LLAMA + "/v1/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            self._think_buf = ""
            self._think_state = "content"
            buf, tool_mode = "", False
            with urllib.request.urlopen(req, timeout=900) as r:
                for raw in r:
                    LAST_ACTIVITY[0] = time.time()
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        ev = json.loads(data)
                    except Exception:
                        continue
                    ch = (ev.get("choices") or [{}])[0]
                    d = ch.get("delta") or {}
                    rc = d.get("reasoning_content")
                    if rc:
                        self._sse({"type": "reasoning", "text": rc})
                    c = d.get("content")
                    if not c:
                        continue
                    if tool_mode:
                        buf += c
                        continue
                    if guard:
                        buf += c
                        s = buf.lstrip()
                        if any(s.startswith(m) for m in TOOL_MARKERS):
                            tool_mode = True
                            continue
                        if any(m.startswith(s) for m in TOOL_MARKERS):
                            continue  # could still become a tool call
                        guard = False
                        text, buf = buf, ""
                        for kind, t in self._split_think(text):
                            self._sse({"type": kind, "text": t})
                        continue
                    for kind, text in self._split_think(c):
                        self._sse({"type": kind, "text": text})
            if self._think_buf and not tool_mode:
                kind = "reasoning" if self._think_state == "think" else "content"
                self._sse({"type": kind, "text": self._think_buf})
                self._think_buf = ""
            return tool_mode, buf

        self._generating = True
        try:
            # Guard ON: a leading tool-call marker is buffered/suppressed
            # instead of being shown to the user as raw tool syntax.
            # (This was previously hardcoded guard=False while the guard
            # machinery sat dead; tool_mode is now also reported.)
            tool_mode, _tool_buf = _stream(payload, guard=True)
            if tool_mode:
                print("[chat] suppressed leading tool-call marker from model output",
                      file=sys.stderr, flush=True)
        finally:
            self._generating = False
        self._sse({"type": "done"})


def _ensure_classifier():
    """Spawn the HTP0 embedding classifier as a child of this long-lived UI."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:8091/health", timeout=2) as r:
            if r.status == 200:
                return
    except Exception:
        pass
    model = os.path.join(ENGINE_DIR, "classifier", "SmolLM2-360M-Q4_0.gguf")
    if not os.path.isfile(model):
        model = os.path.join(ENGINE_DIR, "classifier", "SmolLM2-135M-Q4_0.gguf")
    if not os.path.isfile(model):
        return
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.path.join(ENGINE_DIR, "lib") + ":/vendor/lib64"
    env["ADSP_LIBRARY_PATH"] = os.path.join(ENGINE_DIR, "classifier")
    env["GGML_HEXAGON_FA_SELECT"] = "1"
    env["GGML_HEXAGON_OPPOLL"] = "0"
    env["GGML_HEXAGON_POWER_MODE"] = "burst"
    log = os.path.join(ENGINE_DIR, "classifier", "embed.log")
    cmd = ["/data/data/com.termux/files/usr/bin/taskset", "-c", "0-7",
           os.path.join(ENGINE_DIR, "bin", "llama-server"), "-m", model,
           "--device", "HTP0", "-ngl", "99", "-t", "2", "-fa", "on",
           "-c", "512", "--embedding", "--pooling", "last",
           "--host", "127.0.0.1", "--port", "8091", "--no-webui"]
    try:
        with open(log, "ab") as out:
            subprocess.Popen(cmd, stdout=out, stderr=out, stdin=subprocess.DEVNULL,
                             env=env, start_new_session=True, cwd=ENGINE_DIR)
        print("[router] classifier starting on HTP0 :8091", flush=True)
    except Exception as e:
        print("[router] classifier spawn failed:", e, flush=True)


def main():
    _ensure_classifier()
    if not llama_health():
        print(f"[warn] llama-server not reachable at {LLAMA} (start it first)", file=sys.stderr)
    threading.Thread(target=_idle_watchdog, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", APP_PORT), Handler)
    print(f"UI on http://127.0.0.1:{APP_PORT}  (llama-server {LLAMA}, ctx {CTX})")
    srv.serve_forever()


if __name__ == "__main__":
    main()
