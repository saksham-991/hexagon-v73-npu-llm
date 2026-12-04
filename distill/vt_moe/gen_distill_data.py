#!/usr/bin/env python3
"""Generate teacher answers from dense VibeThinker for blob fine-tuning."""
import argparse
import json
import os
import re
import sys
import urllib.request

URL = "http://127.0.0.1:8090/v1/chat/completions"


def ask(question, max_tokens):
    body = json.dumps({
        "model": "vibethinker",
        "messages": [{"role": "user", "content": question}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    ans = m.get("content", "").strip()
    reasoning = m.get("reasoning_content", "").strip()
    # VibeThinker emits <think>...</think> inline in content; strip it.
    ans = re.sub(r"<think>[\s\S]*?</think>", "", ans).strip()
    if not ans and reasoning:
        ans = reasoning.strip()
    return ans, reasoning


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="linux")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=900)
    ap.add_argument("--out", default="out/blob-train.jsonl")
    a = ap.parse_args()

    seeds = os.path.expanduser("~/npu-llm/distill/seeds/%s.jsonl" % a.domain)
    qs = []
    for line in open(seeds):
        try:
            rec = json.loads(line)
        except Exception:
            continue
        for m in rec.get("messages", []):
            if m.get("role") == "user" and m.get("content"):
                qs.append(m["content"].strip().replace("\n", " ")[:500])
    qs = qs[:a.limit]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for i, q in enumerate(qs):
            ans, reasoning = ask(q, a.max_tokens)
            if not ans:
                print("skip empty", i, flush=True)
                continue
            f.write(json.dumps({"messages": [
                {"role": "user", "content": q},
                {"role": "assistant", "content": ans},
            ], "domain": a.domain}) + "\n")
            print(i, len(ans), flush=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
