#!/usr/bin/env python3
"""Build a same-tokenizer speculative draft by truncating VibeThinker-3B.

Only the first N layers are written, so the GGUF converter sees a consistent
config and checkpoint. Using VibeThinker's own weights guarantees the draft
uses the exact target tokenizer (required for speculative decoding).
"""
import argparse
import gc
import json
import os

import torch
from safetensors.torch import save_file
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
    cfg = model.config.to_dict()
    total = cfg["num_hidden_layers"]
    assert 0 < a.layers < total
    cfg["num_hidden_layers"] = a.layers

    new_sd = {}
    for k, v in model.state_dict().items():
        if k.startswith("model.layers."):
            idx = int(k.split(".")[2])
            if idx >= a.layers:
                continue
        new_sd[k] = v.to(torch.float16)
    del model
    gc.collect()
    if "lm_head.weight" in new_sd and "model.embed_tokens.weight" in new_sd:
        new_sd["lm_head.weight"] = new_sd["lm_head.weight"].clone()

    os.makedirs(a.out, exist_ok=True)
    save_file(new_sd, os.path.join(a.out, "model.safetensors"))
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    tok.save_pretrained(a.out)
    print(f"saved draft with {a.layers}/{total} layers to {a.out}")


if __name__ == "__main__":
    main()
