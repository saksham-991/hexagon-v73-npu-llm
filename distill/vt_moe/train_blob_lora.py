#!/usr/bin/env python3
"""LoRA-fine-tune one expert blob on dense-teacher answers (CPU)."""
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
            text = tok.apply_chat_template(r["messages"], tokenize=False,
                                          add_generation_prompt=False)
            ids = tok(text + tok.eos_token, truncation=True, max_length=maxlen)["input_ids"]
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
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="out/blob3-trained")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--maxlen", type=int, default=640)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = [json.loads(l) for l in open(a.data)]
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    args = TrainingArguments(
        output_dir=a.out + "-ckpt", num_train_epochs=a.epochs,
        per_device_train_batch_size=4, gradient_accumulation_steps=2,
        learning_rate=1e-4, logging_steps=10, save_strategy="no",
        report_to=[], dataloader_num_workers=2, remove_unused_columns=False,
        use_cpu=True, seed=42)
    trainer = Trainer(model=model, args=args, train_dataset=DS(rows, tok, a.maxlen),
                      data_collator=lambda b: collate(b, tok.pad_token_id))
    trainer.train()
    merged = model.merge_and_unload()
    merged.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
