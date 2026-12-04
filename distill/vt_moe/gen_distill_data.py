#!/usr/bin/env python3
"""Generate teacher answers from dense VibeThinker for blob fine-tuning."""
import argparse
import glob
import json
import os
import re
import sys
import urllib.request

URL = "http://127.0.0.1:8090/v1/chat/completions"


def wait_engine():
    import time
    for _ in range(60):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8090/health", timeout=3) as r:
                if json.load(r).get("status") == "ok":
                    return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("engine never became healthy")


def ping_ui():
    try:
        urllib.request.urlopen(urllib.request.Request(
            "http://127.0.0.1:8080/api/engine/ping", data=b"{}",
            headers={"Content-Type": "application/json"}, method="POST"), timeout=5).read()
    except Exception:
        pass


def ask(question, max_tokens):
    import time
    body = json.dumps({
        "model": "vibethinker",
        "messages": [{"role": "user", "content": question}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }).encode()
    for attempt in range(4):
        ping_ui()
        wait_engine()
        req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.load(r)
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5)
    m = d["choices"][0]["message"]
    ans = m.get("content", "").strip()
    reasoning = m.get("reasoning_content", "").strip()
    # VibeThinker emits <think>...</think> inline in content; strip it.
    if "<think>" in ans:
        if "</think>" in ans:
            ans = ans.split("</think>", 1)[1].strip()
        else:
            ans = ""  # unfinished reasoning: this sample is unusable
    return ans, reasoning


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="linux")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=900)
    ap.add_argument("--out", default="out/blob-train.jsonl")
    a = ap.parse_args()

    root = os.path.expanduser("~/npu-llm")
    files = [os.path.join(root, "distill/seeds/%s.jsonl" % a.domain)]
    files += glob.glob(os.path.join(root, "distill/data/*.jsonl"))
    aliases = {"linux": {"linux", "systems"}}.get(a.domain, {a.domain})
    qs = []
    for fp in files:
        if not os.path.isfile(fp):
            continue
        for line in open(fp):
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("domain") and rec["domain"] not in aliases:
                continue
            for m in rec.get("messages", []):
                if m.get("role") == "user" and m.get("content"):
                    qs.append(m["content"].strip().replace("\n", " ")[:500])
    qs = list(dict.fromkeys(qs))[:a.limit]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rows = []
    for i, q in enumerate(qs):
        try:
            ans, reasoning = ask(q + " Be brief. Finish your reasoning and give a short answer.", a.max_tokens)
        except Exception as e:
            print("skip error", i, str(e)[:100], flush=True)
            continue
        if not ans:
            print("skip empty", i, flush=True)
            continue
        rows.append({"messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": ans},
        ], "domain": a.domain})
        print(i, len(ans), flush=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("wrote", len(rows), "to", a.out)


if __name__ == "__main__":
    main()
