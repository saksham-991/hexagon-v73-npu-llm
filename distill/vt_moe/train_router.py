#!/usr/bin/env python3
"""Fine-tune the 135M classifier to decide KEEP vs SWITCH <topic>."""
import argparse
import json

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


class DS:
    def __init__(self, rows, tok, maxlen):
        self.ex = []
        for r in rows:
            ids = tok(r["text"] + tok.eos_token, truncation=True,
                      max_length=maxlen)["input_ids"]
            self.ex.append({"input_ids": ids, "labels": list(ids)})

    def __len__(self):
        return len(self.ex)

    def __getitem__(self, i):
        return self.ex[i]


def collate(batch, pad):
    n = max(len(b["input_ids"]) for b in batch)
    ids, lab, mask = [], [], []
    for b in batch:
        k = n - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad] * k)
        lab.append(b["labels"] + [-100] * k)
        mask.append([1] * len(b["input_ids"]) + [0] * k)
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab),
            "attention_mask": torch.tensor(mask)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    ap.add_argument("--data", default="out/router-train.jsonl")
    ap.add_argument("--out", default="out/blob-router")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--maxlen", type=int, default=192)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = [json.loads(l) for l in open(a.data)]
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=a.out + "-ckpt", num_train_epochs=a.epochs,
        per_device_train_batch_size=16, learning_rate=1.5e-4,
        logging_steps=50, save_strategy="no", report_to=[],
        dataloader_num_workers=2, remove_unused_columns=False,
        use_cpu=True, seed=42,
    )
    # Llama-style config so llama.cpp's converter recognises the merged model.
    model.config.architectures = ["LlamaForCausalLM"]
    model.config.model_type = "llama"
    trainer = Trainer(model=model, args=args, train_dataset=DS(rows, tok, a.maxlen),
                      data_collator=lambda b: collate(b, tok.pad_token_id))
    trainer.train()
    merged = model.merge_and_unload()
    merged.config.architectures = ["LlamaForCausalLM"]
    merged.config.model_type = "llama"
    merged.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    print("saved router to", a.out)


if __name__ == "__main__":
    main()
