#!/usr/bin/env python3
"""Build a same-tokenizer draft model by truncating VibeThinker-3B layers.

Speculative decoding requires the draft to use the exact target tokenizer.
Taking the first N layers of VibeThinker itself guarantees that and gives a
draft whose distribution is close to the target (high acceptance).
"""
import argparse
import os
import shutil

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="WeiboAI/VibeThinker-3B")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--out", default="out/vt-draft")
    a = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    cfg = model.config
    total = cfg.num_hidden_layers
    assert 0 < a.layers < total
    cfg.num_hidden_layers = a.layers

    keep = []
    for k, v in model.state_dict().items():
        if k.startswith("model.layers."):
            idx = int(k.split(".")[2])
            if idx >= a.layers:
                continue
        keep.append((k, v))
    new_sd = dict(keep)
    model.load_state_dict(new_sd, strict=False)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    print(f"saved draft with {a.layers}/{total} layers to {a.out}")


if __name__ == "__main__":
    main()
