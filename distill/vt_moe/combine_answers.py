#!/usr/bin/env python3
"""Combine per-question teacher answers from artifacts into one JSONL."""
import glob
import json
import os

rows = []
paths = glob.glob("answers/teacher-*/answer.json")
paths.sort(key=lambda p: int(p.split("teacher-")[1].split("/")[0]))
for f in paths:
    d = json.load(open(f))
    if d["messages"][1]["content"]:
        rows.append(d)
os.makedirs("out", exist_ok=True)
with open("out/linux-distill.jsonl", "w") as out:
    for r in rows:
        out.write(json.dumps(r) + "\n")
print("combined", len(rows))
