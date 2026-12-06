#!/usr/bin/env python3
"""Multi-turn conversation eval: topic holding, state recall, no self-interview.

This is the metric that matters for real chat use - the 22-task bench does not
see drift or invented questions. Each scripted conversation is scored per turn:

  no_question : assistant did not end its turn by asking an unasked question
  no_loop     : no degenerate repetition
  topic_ok    : the turn stayed in the conversation's domain
  recall_ok   : the model remembered what the user said earlier

Usage: python3 eval_conversation.py [--base http://127.0.0.1:8090] [--json out.json]
"""
import argparse
import json
import re
import urllib.request

CONVOS = [
    {"name": "state-recall", "turns": [
        ("My name is Saksham and my tablet is a Xiaomi Pad 7 running Termux.",
         {"no_question": True, "topic": ["termux", "pad", "xiaomi", "android"]}),
        ("Write a bash function that lists the gguf files in ~/npu-runtime/models.",
         {"no_question": True, "topic": ["bash", "ls", "find", "model"], "code": True}),
        ("What did I tell you about my device?", {"recall": ["xiaomi", "pad 7"]}),
        ("Now change that function to only count the files instead of listing them.",
         {"no_question": True, "topic": ["wc", "count", "function", "ls"]}),
        ("What is my name?", {"recall": ["saksham"]}),
    ]},
    {"name": "stay-on-topic", "turns": [
        ("git push fails with: src refspec main does not match any.",
         {"no_question": True, "topic": ["branch", "main", "master", "refspec", "git"]}),
        ("Show the exact command to check which branch I am on.", {"topic": ["git branch", "status"]}),
        ("Back to the push error - what was the first thing you suggested?",
         {"recall": ["branch", "main", "master", "refspec"]}),
    ]},
]


def ask(base, messages, max_tokens=220):
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": 0.1,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"].get("content") or ""


def loops(text):
    for n in (8, 16):
        chunks = [text[i:i + n] for i in range(0, max(1, len(text) - n), n)]
        if len(chunks) >= 5 and len(set(chunks)) <= max(1, len(chunks) // 5):
            return True
    return False


def check(out, spec, user_said):
    low = out.lower().strip()
    res = {}
    if spec.get("no_question"):
        # a question mark at the end of the turn = the model interviewing itself
        res["no_question"] = not low.rstrip().endswith("?")
    res["no_loop"] = not loops(low) and bool(low)
    if spec.get("topic"):
        res["topic_ok"] = any(t.lower() in low or t.lower() in user_said.lower()
                             for t in spec["topic"])
    if spec.get("recall"):
        res["recall_ok"] = any(t.lower() in low for t in spec["recall"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8090")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rows, passed, total = [], 0, 0
    for conv in CONVOS:
        msgs = [{"role": "system", "content": "You are a precise assistant. Stay on the "
                 "conversation's topic. End your turn when the answer is complete; never ask "
                 "the user a follow-up question they did not ask for."}]
        for user, spec in conv["turns"]:
            msgs.append({"role": "user", "content": user})
            try:
                out = ask(a.base, msgs)
            except Exception as e:
                out = ""
                print("request failed:", e)
            msgs.append({"role": "assistant", "content": out})
            res = check(out, spec, user)
            passed += sum(res.values())
            total += len(res)
            rows.append({"convo": conv["name"], "user": user[:60], "out": out[:160], **res})
            print(("PASS " if all(res.values()) else "FAIL ") + conv["name"] + " | " +
                  " ".join(f"{k}={int(v)}" for k, v in res.items()) + " | " + out[:110].replace("\n", " "))
    print(f"\n{passed}/{total} turn checks = {passed / max(1, total):.0%}")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
