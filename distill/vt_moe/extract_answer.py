#!/usr/bin/env python3
"""Turn raw llama-cli output into a clean teacher answer JSON."""
import json
import sys

idx = int(sys.argv[1])
questions = json.load(open("distill/vt_moe/data/linux-questions.json"))
q = questions[idx]
c = open("raw.txt", errors="ignore").read().strip()
if "</think>" in c:
    c = c.split("</think>", 1)[1].strip()
c = c.replace("<think>", "").strip()
json.dump({"messages": [{"role": "user", "content": q},
                        {"role": "assistant", "content": c}], "domain": "linux"},
          open("answer.json", "w"))
print("answer chars", len(c))
