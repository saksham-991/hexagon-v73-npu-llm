#!/usr/bin/env python3
"""LoRA-fine-tune one expert blob on dense-teacher answers (CPU, manual loop)."""
import argparse
import json
import os

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="out/blob3-trained")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--maxlen", type=int, default=512)
    ap.add_argument("--batch", type=int, default=2)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = [json.loads(l) for l in open(a.data)]
    samples = []
    for r in rows:
        text = tok.apply_chat_template(r["messages"], tokenize=False,
                                      add_generation_prompt=False)
        ids = tok(text + tok.eos_token, truncation=True, max_length=a.maxlen)["input_ids"]
        samples.append(ids)

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    model.train()

    step = 0
    for epoch in range(a.epochs):
        for i in range(0, len(samples), a.batch):
            batch = samples[i:i + a.batch]
            n = max(len(x) for x in batch)
            ids = torch.tensor([x + [tok.pad_token_id] * (n - len(x)) for x in batch])
            mask = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in batch])
            labels = ids.clone()
            labels[mask == 0] = -100
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            step += 1
            print(f"epoch {epoch} step {step} loss {out.loss.item():.4f}", flush=True)

    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
