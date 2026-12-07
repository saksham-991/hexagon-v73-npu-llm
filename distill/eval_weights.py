#!/usr/bin/env python3
"""Turn the previous run's eval JSONs into per-domain data weights.

Reads bench-new.json / search-new.json / conv-new.json and prints a JSON map
like {"coding": 2, "web_search": 2, "attention": 1.5} for build_heavy_dataset.
Missing or crashed evals are ignored - the worst case is the default mix.
"""
import glob
import json
import os
import sys


def load(pattern):
    for p in sorted(glob.glob(pattern)):
        try:
            return json.load(open(p))
        except Exception:
            pass
    return None


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else '.'
    w = {}

    def bump(domain, factor):
        w[domain] = max(w.get(domain, 1.0), factor)

    bench = load(os.path.join(root, '*bench-new.json'))
    if bench:
        per = bench.get('per_suite') or {}
        def rate(k):
            p, n = per.get(k, [0, 1])
            return p / max(1, n)
        if rate('toolcall') < 0.8:
            bump('tool_calling', 2.0); bump('decision', 1.5)
        if rate('swe') < 0.7:
            bump('coding', 2.0); bump('debug_protocol', 1.5)
        if rate('terminal') < 0.7:
            bump('linux_shell', 1.5); bump('android', 1.5)

    search = load(os.path.join(root, '*search-new.json'))
    if isinstance(search, list) and search:
        ok = sum(1 for r in search if all(v for k, v in r.items() if isinstance(v, bool)))
        if ok / len(search) < 0.6:
            bump('web_search', 2.0)

    conv = load(os.path.join(root, '*conv-new.json'))
    # A dead llama-server makes eval_conversation write empty outputs with
    # no_loop=False; those rows are a broken eval, not a model failure.
    if isinstance(conv, list):
        conv = [r for r in conv if str(r.get('out', '')).strip()]
    if conv:
        def fail_rate(key):
            seen = [r for r in conv if key in r]
            return sum(0 if r[key] else 1 for r in seen) / max(1, len(seen))
        if fail_rate('recall_ok') > 0.3:
            bump('attention', 2.0); bump('multiturn', 2.0)
        if fail_rate('no_question') > 0.2:
            bump('clean_turn', 2.0); bump('chat', 1.5)
        if fail_rate('no_loop') > 0.2:
            bump('brevity', 1.5); bump('clean_turn', 1.5)

    print(json.dumps(w))


if __name__ == '__main__':
    main()
