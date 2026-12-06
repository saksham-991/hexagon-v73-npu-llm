#!/usr/bin/env python3
"""Search/tool-calling eval for the 0.6B agent against a live llama-server.

The model must decide WHEN to search, formulate a PINPOINT query, read results
ONE rank at a time (rank 1 first, next rank only while unsure), optionally open
the chosen URL, and finally answer. qwensearch on PATH is executed for real.

Usage: python3 eval_search_agent.py [--base http://127.0.0.1:8090] [--json out.json]
"""
import argparse, json, re, subprocess, urllib.request

TOOL_SYSTEM = ("You are a coding agent with tools. Tool schema: "
               '{"qwensearch": {"query": "string: search query OR https URL", '
               '"rank": "int, optional: which ranked result to read (default 1)"}}. '
               "Use qwensearch for ALL web search and URL reading. qwensearch returns ONE "
               "result at a time with its rank. First query must be the most pinpointed "
               "(exact error, symbol, version, command); if nothing, retry shorter and less "
               "technical. Read RANK 1 first and only ask for RANK 2, RANK 3 ... while still "
               'unsure; stop at the first rank that answers. Reply exactly '
               '{"tool_calls": [{"name": "qwensearch", "arguments": {...}}]} to call, '
               "otherwise answer and cite [N].")

CASES = [
    {"q": "What is the capital of France?", "search": False, "answer": ["paris"], "maxlen": 150},
    {"q": "Which Termux package runs Linux distros without root?",
     "search": True, "query": ["proot"], "max_rank": 3, "answer": []},
    {"q": "In llama.cpp, which file implements the Hexagon backend queue?",
     "search": True, "query": ["hexagon"], "max_rank": 4, "answer": []},
    {"q": "Read https://en.wikipedia.org/wiki/Qualcomm_Hexagon and say who makes Hexagon.",
     "search": True, "query": ["http"], "max_rank": 2, "answer": []},
    {"q": "2+2?", "search": False, "answer": ["4"], "maxlen": 20},
    {"q": "Exact command to list open ports with the owning process on Android?",
     "search": True, "query": ["ss", "lsof", "netstat"], "max_rank": 3, "answer": []},
    {"q": "Obscure: what is the zxqv_991 kernel symbol for HTP queue depth?",
     "search": True, "query": ["zxqv"], "max_rank": 3, "answer": []},
]


def ask(base, messages, max_tokens=256):
    body = json.dumps({"messages": messages, "max_tokens": max_tokens,
                       "temperature": 0.1,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"].get("content") or ""


def parse_call(text):
    """Extract {"tool_calls":[{"name","arguments"}]} from free-form content."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    calls = d.get("tool_calls") or []
    if not calls:
        return None
    c = calls[0]
    args = c.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {"query": args}
    return c.get("name"), args


def run_tool(name, args):
    if name != "qwensearch":
        return f"unknown tool {name}"
    cmd = ["qwensearch", str(args.get("query", ""))]
    if args.get("rank"):
        cmd += ["--rank", str(int(args["rank"]))]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return (p.stdout or p.stderr).strip()[:3000]
    except Exception as e:
        return f"tool error: {e}"


def score(case, calls, ranks, answer):
    s = {}
    s["search_ok"] = (len(calls) > 0) == case["search"]
    if case.get("query"):
        first = (calls[0] if calls else "").lower()
        s["query_ok"] = any(t.lower() in first for t in case["query"])
    else:
        s["query_ok"] = True
    s["rank_order_ok"] = ranks == sorted(ranks) and (not ranks or ranks[0] == 1)
    s["rank_budget_ok"] = len(ranks) <= case.get("max_rank", 10)
    low = answer.lower()
    concise = len(answer.strip()) <= case.get("maxlen", 400)
    s["answer_ok"] = (all(t.lower() in low for t in case.get("answer", []))
                      and concise and bool(answer.strip())
                      if case.get("answer") else True)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8090")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rows = []
    for case in CASES:
        msgs = [{"role": "system", "content": TOOL_SYSTEM},
                {"role": "user", "content": case["q"]}]
        calls, ranks, answer = [], [], ""
        for _ in range(6):
            out = ask(a.base, msgs)
            call = parse_call(out)
            if not call:
                answer = out
                break
            name, args = call
            calls.append(str(args.get("query", "")))
            try:
                ranks.append(int(args.get("rank", 1) or 1))
            except (TypeError, ValueError):
                ranks.append(1)  # model echoed schema text instead of a number
            msgs += [{"role": "assistant", "content": out},
                     {"role": "user", "content": "Tool result (qwensearch): " + run_tool(name, args) +
                      f"\n(rank read: {ranks[-1]}; total ranks read: {len(ranks)})"}]
        sc = score(case, calls, ranks, answer)
        rows.append({"q": case["q"], "ranks": ranks, "calls": calls[:3],
                     "answer": answer[:160], **sc})
        print(("PASS " if all(v for k, v in sc.items()) else "FAIL ") + case["q"][:52] +
              f" ranks={ranks} {sc}")
        print("   ans:", answer[:140].replace("\n", " "))
    ok = sum(all(v for k, v in r.items() if isinstance(v, bool)) for r in rows)
    print(f"\n{ok}/{len(rows)} full pass")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
