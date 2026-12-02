#!/usr/bin/env python3
"""NPU TUI — Claude-Code-style terminal chat for the local Hexagon NPU models.

Runs against the local llama-server (OpenAI-compatible) on :8090, or the UI
proxy on :8080. Supports streaming, tool calling, thinking mode, model switching,
mouse clicks and scrolling (Textual).

Usage:
  python3 tui/npu_tui.py            # default: http://127.0.0.1:8090
  NPU_BASE=http://127.0.0.1:8080 python3 tui/npu_tui.py
"""
import json
import os
import subprocess
import sys
import urllib.request
import urllib.error
from pathlib import Path

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll, Horizontal
from textual.widgets import (
    Header, Footer, Static, Input, Button, Select, Markdown, Collapsible, Label,
)
from textual import work
from textual.worker import Worker

BASE = os.environ.get("NPU_BASE", "http://127.0.0.1:8090").rstrip("/")
MODEL = os.environ.get("NPU_MODEL", "")
THINK = os.environ.get("NPU_THINK", "1") == "1"
MODELS_DIR = os.environ.get("NPU_MODELS_DIR", "/data/local/tmp/qwen-npu/models")

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file's contents.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write content to a file (creates/overwrites).",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace old_text with new_text in a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}}},
    {"type": "function", "function": {"name": "run_shell", "description": "Run a shell command and return output.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "glob_files", "description": "Find files matching a glob pattern.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "grep_files", "description": "Search file contents for a pattern.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "webfetch", "description": "Fetch a URL and return its text.",
        "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
]

SYSTEM = ("You are a helpful coding assistant running locally on the device's NPU. "
          "Use tools when needed. Be concise. Think step by step when useful.")


def api_chat(messages, model, think, stream=True, tools=None):
    payload = {
        "messages": messages,
        "stream": stream,
        "max_tokens": 1024,
        "temperature": 0.4 if not think else 0,
        "chat_template_kwargs": {"enable_thinking": bool(think)},
    }
    if model:
        payload["model"] = model
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=data,
                                headers={"Content-Type": "application/json"}, method="POST")
    return urllib.request.urlopen(req, timeout=300)


def run_tool(name, args):
    try:
        if name == "read_file":
            p = Path(args["path"])
            return p.read_text(errors="replace")[:20000]
        if name == "write_file":
            Path(args["path"]).parent.mkdir(parents=True, exist_ok=True)
            Path(args["path"]).write_text(args["content"])
            return f"wrote {args['path']} ({len(args['content'])} bytes)"
        if name == "edit_file":
            p = Path(args["path"])
            s = p.read_text()
            if args["old_text"] not in s:
                return "error: old_text not found"
            p.write_text(s.replace(args["old_text"], args["new_text"], 1))
            return f"edited {args['path']}"
        if name == "run_shell":
            r = subprocess.run(args["command"], shell=True, capture_output=True, text=True, timeout=120)
            out = (r.stdout or "") + (r.stderr or "")
            return f"exit={r.returncode}\n{out[:8000]}"
        if name == "glob_files":
            root = Path(args.get("path") or ".")
            return "\n".join(str(p) for p in root.glob(args["pattern"]))[:8000] or "(no matches)"
        if name == "grep_files":
            root = Path(args.get("path") or ".")
            import re
            res = []
            for p in root.rglob("*"):
                if not p.is_file():
                    continue
                try:
                    for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                        if args["pattern"] in line:
                            res.append(f"{p}:{i}: {line}")
                            if len(res) > 200:
                                break
                except Exception:
                    pass
                if len(res) > 200:
                    break
            return "\n".join(res) or "(no matches)"
        if name == "webfetch":
            with urllib.request.urlopen(args["url"], timeout=60) as r:
                raw = r.read(200000)
            text = raw.decode("utf-8", "replace")
            return text[:12000]
        return f"unknown tool {name}"
    except Exception as e:
        return f"error: {e}"


class ChatMessage(Static):
    def __init__(self, role, text="", reasoning=None):
        super().__init__("")
        self.role = role
        self.text = text
        self.reasoning = reasoning
        self.add_class(role)

    def compose(self):
        if self.role == "user":
            yield Static(f"[bold cyan]You:[/bold cyan] {self.text}", markup=True)
        else:
            if self.reasoning:
                with Collapsible(title="Thinking", collapsed=False):
                    yield Static(self.reasoning)
            yield Static(f"[bold green]Assistant:[/bold green] {self.text}", markup=True)


class NpuTui(App):
    CSS = """
    Screen { background: #0b0d10; }
    #chat { height: 1fr; padding: 1 2; }
    #inputrow { height: 3; }
    #prompt { width: 1fr; }
    .user { color: #9cdcfe; margin: 1 0; }
    .assistant { color: #d4d4d4; margin: 1 0; }
    .tool { color: #ce9178; margin: 0 0 1 2; }
    .sys { color: #6a9955; margin: 1 0; text-style: italic; }
    Collapsible { margin: 0 0 1 0; }
    """
    BINDINGS = [
        Binding("ctrl+c", "quit", "Quit"),
        Binding("ctrl+l", "clear", "Clear"),
        Binding("ctrl+t", "toggle_think", "Think"),
        Binding("ctrl+m", "pick_model", "Model"),
    ]

    def __init__(self):
        super().__init__()
        self.messages = [{"role": "system", "content": SYSTEM}]
        self.model = MODEL
        self.think = THINK
        self.busy = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with VerticalScroll(id="chat"):
            yield Static("[dim]NPU TUI ready. Type a message, Enter to send. Ctrl+C quit, Ctrl+T toggle think, Ctrl+L clear.[/dim]", classes="sys")
        with Horizontal(id="inputrow"):
            yield Input(placeholder="Message… (Enter to send)", id="prompt")
            yield Button("Send", id="send")
        yield Footer()

    def on_mount(self):
        if not self.model:
            self.model = self._first_model()
        self.title = f"NPU TUI — {self.model or 'no model'} — think={'on' if self.think else 'off'}"

    def _first_model(self):
        try:
            with open(MODELS_DIR + "/selected") as f:
                return f.read().strip()
        except Exception:
            pass
        try:
            return sorted(os.listdir(MODELS_DIR))[0]
        except Exception:
            return ""

    def _models(self):
        try:
            return sorted(x for x in os.listdir(MODELS_DIR) if x.endswith(".gguf"))
        except Exception:
            return []

    async def on_button_pressed(self, event):
        if event.button.id == "send":
            await self.send_message()

    async def on_input_submitted(self, event):
        await self.send_message()

    async def send_message(self):
        if self.busy:
            return
        inp = self.query_one("#prompt", Input)
        text = inp.value.strip()
        if not text:
            return
        inp.value = ""
        self.busy = True
        chat = self.query_one("#chat", VerticalScroll)
        await chat.mount(ChatMessage("user", text))
        chat.scroll_end(animate=False)
        self.messages.append({"role": "user", "content": text})
        await self.run_agent(chat)

    @work(exclusive=True)
    async def run_agent(self, chat):
        try:
            # agent loop
            while True:
                # stream
                assistant_text = ""
                reasoning_text = ""
                tool_calls = []
                cur_tc = None
                msg_widget = None
                try:
                    resp = api_chat(self.messages, self.model, self.think, stream=True, tools=TOOLS)
                except Exception as e:
                    await chat.mount(Static(f"[red]request error: {e}[/red]", classes="sys"))
                    break
                import time
                for raw in resp:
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
                    delta = ch.get("delta") or {}
                    if delta.get("reasoning_content"):
                        reasoning_text += delta["reasoning_content"]
                    if delta.get("content"):
                        assistant_text += delta["content"]
                    if delta.get("tool_calls"):
                        for tc in delta["tool_calls"]:
                            idx = tc.get("index", 0)
                            if cur_tc is None or idx != cur_tc["_idx"]:
                                if cur_tc is not None:
                                    tool_calls.append(cur_tc)
                                cur_tc = {"_idx": idx, "id": tc.get("id"), "name": (tc.get("function") or {}).get("name", ""), "arguments": ""}
                            if tc.get("id"):
                                cur_tc["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                cur_tc["name"] = fn["name"]
                            if fn.get("arguments"):
                                cur_tc["arguments"] += fn["arguments"]
                if cur_tc is not None:
                    tool_calls.append(cur_tc)

                # clean tool_calls
                for tc in tool_calls:
                    tc.pop("_idx", None)
                    try:
                        tc["arguments"] = json.loads(tc["arguments"]) if tc["arguments"] else {}
                    except Exception:
                        tc["arguments"] = {}

                # mount assistant message
                msg = ChatMessage("assistant", assistant_text, reasoning_text if reasoning_text else None)
                await chat.mount(msg)
                chat.scroll_end(animate=False)

                self.messages.append({"role": "assistant", "content": assistant_text or None,
                                     "tool_calls": [{"id": tc["id"], "type": "function",
                                                     "function": {"name": tc["name"],
                                                                  "arguments": json.dumps(tc["arguments"])}} for tc in tool_calls] if tool_calls else None})

                if not tool_calls:
                    break

                # execute tools
                for tc in tool_calls:
                    await chat.mount(Static(f"[dim]→ {tc['name']}({json.dumps(tc['arguments'])[:120]})[/dim]", classes="tool"))
                    chat.scroll_end(animate=False)
                    result = run_tool(tc["name"], tc["arguments"])
                    await chat.mount(Static(f"[dim]← {result[:400]}[/dim]", classes="tool"))
                    chat.scroll_end(animate=False)
                    self.messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
        except Exception as e:
            await chat.mount(Static(f"[red]error: {e}[/red]", classes="sys"))
        finally:
            self.busy = False

    def action_clear(self):
        self.messages = [{"role": "system", "content": SYSTEM}]
        chat = self.query_one("#chat", VerticalScroll)
        for c in list(chat.children):
            c.remove()
        chat.mount(Static("[dim]cleared[/dim]", classes="sys"))

    def action_toggle_think(self):
        self.think = not self.think
        self.title = f"NPU TUI — {self.model} — think={'on' if self.think else 'off'}"

    def action_pick_model(self):
        models = self._models()
        if not models:
            return
        # cycle
        if self.model in models:
            i = (models.index(self.model) + 1) % len(models)
        else:
            i = 0
        self.model = models[i]
        self.title = f"NPU TUI — {self.model} — think={'on' if self.think else 'off'}"


if __name__ == "__main__":
    NpuTui().run()
