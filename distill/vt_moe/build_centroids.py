#!/usr/bin/env python3
"""Learn a tiny centroid head on top of the 360M NPU embedding model.

No gradient training: embed KEEP examples (same topic) and SWITCH examples
(cross topic) through llama-server on HTP0, average them, store normalised
centroids as JSON. Inference is a cosine dot product in pure Python.
"""
import glob
import json
import math
import os
import random
import sys
import urllib.request

URL = os.environ.get("EMBED_URL", "http://127.0.0.1:8091/embedding")
ROOT = os.environ.get("REPO", os.path.expanduser("~/npu-llm"))
OUT = os.environ.get("CENTROIDS", os.path.expanduser("~/npu-runtime/classifier/centroids.json"))
DOMAIN_TOPIC = {"linux": "linux", "systems": "linux", "swe": "coding",
                "coding": "coding", "math": "math", "physics": "physics",
                "android": "android", "english": "general"}
MAX_PER = int(os.environ.get("MAX_PER", "40"))


def embed(text):
    body = json.dumps({"input": text}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.load(r)
    v = d[0]["embedding"][0]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def main():
    random.seed(42)
    qs = {t: [] for t in set(DOMAIN_TOPIC.values())}
    for fp in glob.glob(os.path.join(ROOT, "distill/seeds/*.jsonl")) + \
              glob.glob(os.path.join(ROOT, "distill/data/*.jsonl")):
        for line in open(fp):
            try:
                rec = json.loads(line)
            except Exception:
                continue
            topic = DOMAIN_TOPIC.get(rec.get("domain", ""))
            if topic:
                for m in rec.get("messages", []):
                    if m.get("role") == "user" and m.get("content"):
                        qs[topic].append(m["content"].replace("\n", " ")[:300])
    qs["cooking"] = ["how to make a cake", "how do I bake bread",
                     "what is a substitute for butter", "best way to frost a cake",
                     "what oven temperature for cookies"] * 10
    topics = [t for t, v in qs.items() if v]
    keep, switch = {}, {}
    for i, topic in enumerate(topics):
        same = random.sample(qs[topic], min(MAX_PER, len(qs[topic])))
        keep[topic] = [embed(f"Topic: {topic}\nQuestion: {q}\nDecision:") for q in same]
        other = [t for t in topics if t != topic]
        cross = []
        for t in other[:3]:
            cross += random.sample(qs[t], min(12, len(qs[t])))
        switch[topic] = [embed(f"Topic: {topic}\nQuestion: {q}\nDecision:") for q in cross[:MAX_PER]]
        print(f"{topic}: {len(keep[topic])} keep, {len(switch[topic])} switch", flush=True)

    def mean(vs):
        n = len(vs[0])
        m = [sum(v[j] for v in vs) / len(vs) for j in range(n)]
        norm = math.sqrt(sum(x * x for x in m)) or 1.0
        return [x / norm for x in m]

    out = {"dims": len(next(iter(keep.values()))[0]), "topics": topics,
           "keep": {t: mean(v) for t, v in keep.items()},
           "switch": {t: mean(v) for t, v in switch.items()}}
    with open(OUT, "w") as f:
        json.dump(out, f)
    print("saved", OUT, out["dims"], "dims")


if __name__ == "__main__":
    main()
