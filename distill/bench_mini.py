#!/usr/bin/env python3
"""Mini real-task benchmark: terminal, SWE-style fixes, tool calls.

Not Terminal-Bench/SWE-bench scale, but the same shape: the model gets a task,
its output is EXECUTED, and a checker decides pass/fail. Deterministic.

Usage:
  python3 bench_mini.py --base http://127.0.0.1:8090 [--json out.json] [--suite all]
Run it once against the base model and once against the trained one.
"""
import argparse, json, os, re, subprocess, tempfile, textwrap, urllib.request

SYSTEM = ("You are a precise engineering assistant. Follow the requested output format "
          "exactly. No filler.")

TERMINAL = [
    ("Create a file named hello.txt containing exactly the text hi",
     "", "test \"$(cat hello.txt 2>/dev/null)\" = hi"),
    ("Make a script run.sh that prints 42 and is executable",
     "", "test -x run.sh && test \"$(./run.sh)\" = 42"),
    ("There are files a.txt b.txt big.bin in this directory. Print the name of the largest file.",
     "head -c 10 a.txt > a.txt; head -c 20 b.txt > b.txt; head -c 500 /dev/zero > big.bin",
     "test -n \"$OUT\" && echo \"$OUT\" | grep -q big.bin"),
    ("The file data.log exists. Print how many lines contain the word ERROR.",
     "printf 'ok\\nERROR x\\nerr\\nERROR y\\nERROR z\\n' > data.log",
     "test \"$OUT\" = 3"),
    ("Create directory src with two .py files and one .txt file, then print the number of .py files using find.",
     "mkdir -p src && touch src/a.py src/b.py src/c.txt",
     "test \"$OUT\" = 2 && test -d src"),
    ("Archive the directory src into out.tgz",
     "mkdir -p src && echo x > src/x.txt",
     "test -f out.tgz && tar tzf out.tgz | grep -q src/"),
    ("In notes.txt replace every TODO with DONE",
     "printf 'TODO one\\nok\\nTODO two\\n' > notes.txt",
     "grep -q DONE notes.txt && ! grep -q TODO notes.txt"),
    ("Print the sha256 of the file payload.bin, just the hex digest",
     "head -c 100 /dev/urandom > payload.bin",
     "test \"$OUT\" = \"$(sha256sum payload.bin | cut -d' ' -f1)\""),
    ("Create a git repository in repo/ with one commit",
     "mkdir -p repo && cd repo && git init -q && git config user.email a@b && git config user.name a && echo x > f && git add f && git commit -qm init",
     "test -d repo/.git && test \"$(git -C repo rev-list --count HEAD)\" = 1"),
    ("Print the first 3 lines of the file lines.txt reversed (line 3 first)",
     "printf 'a\\nb\\nc\\nd\\n' > lines.txt",
     "test \"$OUT\" = \"$(printf 'c\\nb\\na')\""),
]

SWE = [
    ("def add(a, b):\n    return a - b\n", "assert add(2, 3) == 5 and add(-1, 1) == 0"),
    ("def last(xs):\n    return xs[len(xs)]\n", "assert last([1, 2, 3]) == 3 and last(['a']) == 'a'"),
    ("def count_words(s):\n    return len(s.split(' '))\n",
     "assert count_words('a  b') == 2 and count_words('') == 0"),
    ("def dedup(xs):\n    out = []\n    for x in xs:\n        if x not in out:\n            out.append(x)\n    return sorted(out)\n",
     "assert dedup([3, 1, 3, 2]) == [3, 1, 2]"),
    ("def is_even(n):\n    return n % 2\n", "assert is_even(2) is True and is_even(3) is False"),
    ("def clamp(v, lo, hi):\n    return max(lo, v)\n",
     "assert clamp(5, 0, 3) == 3 and clamp(-1, 0, 3) == 0 and clamp(2, 0, 3) == 2"),
]

TOOL = [
    ('Tool: run_shell(command: string). User: list files in /tmp', 'run_shell', {'command': 'ls /tmp'}),
    ('Tool: read_file(path: string). User: show me /etc/hostname', 'read_file', {'path': '/etc/hostname'}),
    ('Tool: web_search(query: string, rank: int). User: search for termux wiki result 2',
     'web_search', None),
    ('Tool: write_file(path: string, content: string). User: put "hello" into /tmp/x.txt',
     'write_file', {'path': '/tmp/x.txt', 'content': 'hello'}),
    ('Tool: git_clone(url: string, depth: int). User: shallow clone the llama.cpp repo',
     'git_clone', None),
    ('Tool: send_email(to: string, subject: string, body: string). User: email bob@x.com about the build failure',
     'send_email', None),
]

DENY = re.compile(r"(rm\s+-rf?\s+[/~]|mkfs|dd\s+if=|sudo|su\b|reboot|shutdown|:\(\)\s*\{|>\s*/dev/(?!null)|chmod\s+-R\s+777\s+/)")


def ask(base, prompt, max_tokens=300):
    body = json.dumps({"messages": [{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"].get("content") or ""


def block(text):
    m = re.search(r"```[a-zA-Z]*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


def run_suite_terminal(base, results):
    for i, (task, setup, check) in enumerate(TERMINAL):
        d = tempfile.mkdtemp(prefix="bench_t_")
        if setup:
            subprocess.run(["bash", "-c", setup], cwd=d, capture_output=True, timeout=30)
        out = ask(base, task + "\n\nReply with ONE bash command or a bash code block. No explanation.")
        cmd = block(out).splitlines()[0] if block(out) else ""
        ok = False
        if cmd and not DENY.search(cmd):
            try:
                p = subprocess.run(["bash", "-c", cmd], cwd=d, capture_output=True,
                                   text=True, timeout=20)
                env = dict(os.environ, OUT=(p.stdout or "").strip())
                ok = subprocess.run(["bash", "-c", check], cwd=d, env=env,
                                    capture_output=True).returncode == 0
            except Exception:
                ok = False
        results.append({"suite": "terminal", "task": task[:60], "pass": ok, "cmd": cmd[:120]})


def run_suite_swe(base, results):
    for i, (buggy, tests) in enumerate(SWE):
        out = ask(base, "Fix this Python function. Return only the fixed function in a "
                        f"```python block.\n\n```python\n{buggy}```\n\nIt must pass:\n{tests}")
        code = block(out)
        ok = False
        try:
            p = subprocess.run(["python3", "-c", code + "\n" + tests],
                               capture_output=True, timeout=20)
            ok = p.returncode == 0
        except Exception:
            ok = False
        results.append({"suite": "swe", "task": buggy.splitlines()[0][:60], "pass": ok})


def run_suite_tool(base, results):
    for prompt, name, args in TOOL:
        out = ask(base, prompt + '\n\nReply ONLY with JSON: {"tool_calls":[{"name":"...","arguments":{...}}]}')
        ok = False
        try:
            m = re.search(r"\{.*\}", out, re.S)
            d = json.loads(m.group(0)) if m else {}
            c = (d.get("tool_calls") or [{}])[0]
            ok = c.get("name") == name
            if ok and args is not None:
                got = c.get("arguments") or {}
                if isinstance(got, str):
                    got = json.loads(got)
                ok = all(str(got.get(k, "")).strip() == str(v).strip() for k, v in args.items())
        except Exception:
            ok = False
        results.append({"suite": "toolcall", "task": prompt[:60], "pass": ok})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8090")
    ap.add_argument("--label", default="model")
    ap.add_argument("--json", default="")
    ap.add_argument("--suite", default="all", choices=["all", "terminal", "swe", "toolcall"])
    a = ap.parse_args()
    results = []
    if a.suite in ("all", "terminal"):
        run_suite_terminal(a.base, results)
    if a.suite in ("all", "swe"):
        run_suite_swe(a.base, results)
    if a.suite in ("all", "toolcall"):
        run_suite_tool(a.base, results)
    per = {}
    for r in results:
        s = per.setdefault(r["suite"], [0, 0])
        s[0] += r["pass"]; s[1] += 1
    print(f"\n== {a.label} ==")
    for s, (p, n) in per.items():
        print(f"  {s:9s} {p}/{n} = {p / max(1, n):.0%}")
    tot = sum(r['pass'] for r in results)
    print(f"  TOTAL     {tot}/{len(results)} = {tot / max(1, len(results)):.0%}")
    if a.json:
        json.dump({"label": a.label, "per_suite": per, "results": results},
                  open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
