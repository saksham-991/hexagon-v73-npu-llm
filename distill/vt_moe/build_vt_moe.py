#!/usr/bin/env python3
"""Convert dense WeiboAI/VibeThinker-3B into a Qwen2-MoE with FFN expert slices.

Every expert weight comes from VibeThinker-3B itself: each layer's gate/up/down
matrices are split along the intermediate dimension into N disjoint slices.
With top-1 routing only one slice is read per token, so decode bandwidth drops
by roughly Nx while the attention + embedding weights stay shared.

Router initialisation (training-free first build): for each expert and layer,
use the mean of that expert's gate_proj rows as the router vector. A token
whose hidden state strongly activates an expert's gate channels will score
high for that expert. This is not a trained router; it is a sane starting
point that can later be replaced by a trained one.

Run on a machine with enough RAM for a 3B fp16 model (~7 GB). GitHub Actions
ubuntu-latest (16 GB) is sufficient.
"""
import argparse
import copy
import json
import os

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Qwen2Config,
                          Qwen2ForCausalLM, Qwen2MoeConfig, Qwen2MoeForCausalLM)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="WeiboAI/VibeThinker-3B")
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--out", default="out/vibe-moe")
    args = ap.parse_args()

    K = args.experts
    print(f"Loading dense model {args.model} ...")
    dense = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, low_cpu_mem_usage=True, trust_remote_code=False
    )
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    cfg_dict = copy.deepcopy(dense.config.to_dict())
    sd = dense.state_dict()

    hidden = int(cfg_dict["hidden_size"])
    inter = int(cfg_dict["intermediate_size"])
    layers = int(cfg_dict["num_hidden_layers"])
    assert inter % K == 0, f"intermediate_size {inter} not divisible by experts {K}"
    moe_inter = inter // K

    cfg_dict.update({
        "architectures": ["Qwen2MoeForCausalLM"],
        "model_type": "qwen2_moe",
        "num_experts": K,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": moe_inter,
        "shared_expert_intermediate_size": 0,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
    })
    cfg = Qwen2MoeConfig(**cfg_dict)
    moe = Qwen2MoeForCausalLM(cfg)
    new_sd = {}

    # Everything except the MLPs is unchanged (attention, norms, embeddings).
    for name, tensor in sd.items():
        if ".mlp." not in name:
            new_sd[name] = tensor

    for i in range(layers):
        prefix = f"model.layers.{i}.mlp."
        gate = sd[prefix + "gate_proj.weight"].float()
        up = sd[prefix + "up_proj.weight"].float()
        down = sd[prefix + "down_proj.weight"].float()
        router = torch.zeros((K, hidden), dtype=torch.float32)
        for e in range(K):
            s, t = e * moe_inter, (e + 1) * moe_inter
            ep = prefix + f"experts.{e}."
            new_sd[ep + "gate_proj.weight"] = gate[s:t].to(torch.float16)
            new_sd[ep + "up_proj.weight"] = up[s:t].to(torch.float16)
            new_sd[ep + "down_proj.weight"] = down[:, s:t].to(torch.float16)
            router[e] = gate[s:t].mean(dim=0)
        new_sd[prefix + "gate.weight"] = router.to(torch.float16)
        print(f"layer {i}: {K} experts, moe_inter={moe_inter}, router={tuple(router.shape)}")

    missing, unexpected = moe.load_state_dict(new_sd, strict=False)
    if missing:
        print("WARNING missing keys:", list(missing)[:10])
    if unexpected:
        print("WARNING unexpected keys:", list(unexpected)[:10])

    os.makedirs(args.out, exist_ok=True)
    moe.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "conversion.json"), "w") as f:
        json.dump({"source": args.model, "experts": K, "moe_intermediate_size": moe_inter,
                   "active_params_estimate": None, "router": "gate-mean (training-free)"}, f, indent=2)
    print("Saved MoE checkpoint to", args.out)

    # Per-expert blobs: shared attention/embedding + exactly one FFN slice.
    # Each is a normal dense Qwen2 model (~0.8B params => ~450 MB Q4_0), so a
    # session-level router can keep one resident and swap only on topic change.
    blob_dir = os.path.join(args.out, "blobs")
    os.makedirs(blob_dir, exist_ok=True)
    blob_cfg = copy.deepcopy(cfg_dict)
    blob_cfg.update({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "intermediate_size": moe_inter,
    })
    for key in ("num_experts", "num_experts_per_tok", "moe_intermediate_size",
                "shared_expert_intermediate_size", "decoder_sparse_step", "mlp_only_layers"):
        blob_cfg.pop(key, None)
    bconfig = Qwen2Config(**blob_cfg)
    for e in range(K):
        bsd = {n: t for n, t in sd.items() if ".mlp." not in n}
        s, t = e * moe_inter, (e + 1) * moe_inter
        for i in range(layers):
            p = f"model.layers.{i}.mlp."
            bsd[p + "gate_proj.weight"] = sd[p + "gate_proj.weight"][s:t].to(torch.float16)
            bsd[p + "up_proj.weight"] = sd[p + "up_proj.weight"][s:t].to(torch.float16)
            bsd[p + "down_proj.weight"] = sd[p + "down_proj.weight"][:, s:t].to(torch.float16)
        blob = Qwen2ForCausalLM(bconfig)
        missing, unexpected = blob.load_state_dict(bsd, strict=False)
        if missing or unexpected:
            print(f"WARNING blob {e}: missing={len(missing)} unexpected={len(unexpected)}")
        path = os.path.join(blob_dir, f"vt-expert-{e:02d}")
        blob.save_pretrained(path, safe_serialization=True)
        tok.save_pretrained(path)
        print("Saved blob", path)


if __name__ == "__main__":
    main()
