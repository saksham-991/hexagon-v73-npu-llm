#!/usr/bin/env python3
"""Build a training set for the 135M blob router.

The router sees (current expert topic, user question) and must output KEEP or
SWITCH <topic>. Same-domain questions and generic follow-ups are KEEP;
cross-domain questions are SWITCH. Data comes from this repo's own seed files.
"""
import glob
import json
import os
import random

DOMAIN_TOPIC = {
    "linux": "linux", "systems": "linux", "swe": "coding", "coding": "coding",
    "math": "math", "physics": "physics", "android": "android", "english": "general",
}
FOLLOWUPS = [
    "what else can you say about that?",
    "can you explain that again?",
    "give another example",
    "tell me more",
    "why does that happen?",
    "and what about the most common mistake?",
]


def main():
    random.seed(42)
    questions = {t: [] for t in set(DOMAIN_TOPIC.values())}
    files = glob.glob("distill/seeds/*.jsonl") + glob.glob("distill/data/*.jsonl")
    for fp in files:
        for line in open(fp):
            try:
                rec = json.loads(line)
            except Exception:
                continue
            topic = DOMAIN_TOPIC.get(rec.get("domain", ""))
            if not topic:
                continue
            for m in rec.get("messages", []):
                if m.get("role") == "user" and m.get("content"):
                    questions[topic].append(m["content"].strip().replace("\n", " ")[:400])

    # Synthesise cooking questions so the router has a clearly unrelated topic.
    questions["cooking"] = [
        "how to make a cake", "what is a substitute for butter in baking",
        "how do I bake bread at home", "best way to frost a cake",
        "what temperature should the oven be for cookies",
    ] * 20

    topics = [t for t, q in questions.items() if q]
    rows = []
    for current in topics:
        for q in questions[current]:
            rows.append((current, q, "KEEP"))
        # Add short follow-ups as KEEP (the exact case that must not bounce blobs).
        for _ in range(min(120, len(questions[current]) // 3)):
            rows.append((current, random.choice(FOLLOWUPS), "KEEP"))
        # Cross-domain switches.
        for _ in range(min(250, len(questions[current]))):
            other = random.choice([t for t in topics if t != current])
            rows.append((current, random.choice(questions[other]), "SWITCH " + other))

    random.shuffle(rows)
    os.makedirs("out", exist_ok=True)
    with open("out/router-train.jsonl", "w") as f:
        for current, q, label in rows:
            text = f"Topic: {current}\nQuestion: {q}\nDecision: {label}"
            f.write(json.dumps({"text": text}) + "\n")
    print(f"wrote {len(rows)} router examples to out/router-train.jsonl")


if __name__ == "__main__":
    main()
