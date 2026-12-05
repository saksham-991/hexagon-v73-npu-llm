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
import glob
import gc
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, Qwen2MoeConfig


def save_plain_tokenizer(tok, path):
    """Drop custom-code hooks so the exported blobs load without HF remote code."""
    tok.save_pretrained(path)
    cfg = os.path.join(path, "tokenizer_config.json")
    if os.path.isfile(cfg):
        with open(cfg) as f:
            d = json.load(f)
        d.pop("auto_map", None)
        if d.get("tokenizer_class") == "DreamTokenizer":
            d["tokenizer_class"] = "Qwen2TokenizerFast"
        with open(cfg, "w") as f:
            json.dump(d, f, indent=2)


def cluster_channels(gate, k, size, seed=42):
    """Group FFN channels by gate-weight similarity, then balance to `size`.

    Contiguous slices are disjoint but arbitrary; clustered channels are
    functionally concentrated (similar input directions), so an expert is
    actually specialised rather than a diluted random slice.
    """
    rng = np.random.default_rng(seed)
    x = gate.float().numpy()
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norm, 1e-9)  # cosine clustering
    n = x.shape[0]
    centers = x[rng.choice(n, k, replace=False)].copy()
    for _ in range(8):
        sim = x @ centers.T
        labels = np.argmax(sim, axis=1)
        new = np.stack([x[labels == i].mean(axis=0) if np.any(labels == i)
                        else centers[i] for i in range(k)])
        new /= np.maximum(np.linalg.norm(new, axis=1, keepdims=True), 1e-9)
        if np.allclose(new, centers, atol=1e-6):
            centers = new
            break
        centers = new
    sim = x @ centers.T
    labels = np.argmax(sim, axis=1)

    # Balanced assignment: keep channels of the same cluster together.
    groups = [list(np.where(labels == i)[0]) for i in range(k)]
    for g in groups:
        rng.shuffle(g)
    chosen = [[] for _ in range(k)]
    leftovers = []
    for i, g in enumerate(groups):
        chosen[i] = g[:size]
        leftovers.extend(g[size:])
    for ch in leftovers:
        for i in sorted(range(k), key=lambda j: len(chosen[j])):
            if len(chosen[i]) < size:
                chosen[i].append(ch)
                break
    for i in range(k):
        assert len(chosen[i]) == size, (i, len(chosen[i]), size)
        chosen[i] = sorted(chosen[i])
    return np.array(chosen, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="WeiboAI/VibeThinker-3B")
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--assign", choices=("cluster", "contiguous"), default="cluster")
    ap.add_argument("--out", default="out/vibe-moe")
    ap.add_argument("--gguf-convert", default="", help="convert_hf_to_gguf.py path")
    ap.add_argument("--quantize-bin", default="", help="llama-quantize path")
    ap.add_argument("--gguf-out", default="out/blobs-gguf")
    ap.add_argument("--only-expert", type=int, default=-1)
    ap.add_argument("--layers", type=int, default=0, help="truncate to N layers (0 = all)")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="needed for custom-code models such as apple/DiffuCoder-7B-Instruct")
    args = ap.parse_args()

    K = args.experts
    print(f"Loading dense model {args.model} ...")
    # Custom-code models declare their class via auto_map.AutoModel (DreamModel
    # is not registered with AutoModelForCausalLM), plain Qwen2 is fine either way.
    loader = AutoModel if args.trust_remote_code else AutoModelForCausalLM
    dense = loader.from_pretrained(
        args.model, torch_dtype=torch.float16, low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code
    )
    # Truncate the model itself, not just the state dict: a 7B fp16 state dict
    # does not fit in a free GitHub runner's 16 GB RAM, a 12-layer slice does.
    if args.layers:
        stack = getattr(getattr(dense, "model", None), "layers", None)
        if stack is not None and len(stack) > args.layers:
            total = len(stack)
            del stack[args.layers:]
            dense.config.num_hidden_layers = args.layers
            print(f"truncated model to {args.layers}/{total} layers", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    cfg_dict = copy.deepcopy(dense.config.to_dict())
    # Saved blobs are plain Qwen2; keep no custom-code hooks or diffusion-only
    # keys so the GGUF converter can read them without remote code.
    cfg_dict.pop("auto_map", None)
    cfg_dict.pop("mask_token_id", None)
    sd = dense.state_dict()
    del dense
    gc.collect()
    slug = args.model.replace("/", "--")
    for cache in glob.glob(os.path.expanduser(
            f"~/.cache/huggingface/hub/models--{slug}*")):
        shutil.rmtree(cache, ignore_errors=True)
    print("freed HF download cache", flush=True)

    total_layers = int(cfg_dict["num_hidden_layers"])
    if args.layers:
        cfg_dict["num_hidden_layers"] = args.layers
        sd = {k: v for k, v in sd.items()
              if not (k.startswith("model.layers.") and int(k.split(".")[2]) >= args.layers)}
        print(f"truncated to {args.layers}/{total_layers} layers", flush=True)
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
        "shared_expert_intermediate_size": 1,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
    })
    cfg = Qwen2MoeConfig(**cfg_dict)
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
        if args.assign == "cluster":
            assign = cluster_channels(gate, K, moe_inter)
        else:
            assign = np.arange(inter).reshape(K, moe_inter)
        for e in range(K):
            ii = torch.as_tensor(assign[e], dtype=torch.long)
            ep = prefix + f"experts.{e}."
            new_sd[ep + "gate_proj.weight"] = gate.index_select(0, ii).to(torch.float16)
            new_sd[ep + "up_proj.weight"] = up.index_select(0, ii).to(torch.float16)
            new_sd[ep + "down_proj.weight"] = down.index_select(1, ii).to(torch.float16)
            router[e] = gate.index_select(0, ii).mean(dim=0)
        new_sd[prefix + "gate.weight"] = router.to(torch.float16)
        # Converter expects a shared expert; keep it a single dummy channel so
        # it adds no meaningful params and never affects routing.
        sp = prefix + "shared_expert."
        new_sd[sp + "gate_proj.weight"] = torch.zeros((1, hidden), dtype=torch.float16)
        new_sd[sp + "up_proj.weight"] = torch.zeros((1, hidden), dtype=torch.float16)
        new_sd[sp + "down_proj.weight"] = torch.zeros((hidden, 1), dtype=torch.float16)
        new_sd[prefix + "shared_expert_gate.weight"] = torch.zeros((1, hidden), dtype=torch.float16)
        print(f"layer {i}: {K} experts, moe_inter={moe_inter}, router={tuple(router.shape)}",
              flush=True)

    # Tied embeddings share storage; safetensors needs independent tensors.
    if "lm_head.weight" in new_sd and "model.embed_tokens.weight" in new_sd:
        new_sd["lm_head.weight"] = new_sd["lm_head.weight"].clone()
    os.makedirs(args.out, exist_ok=True)
    save_file(new_sd, os.path.join(args.out, "model.safetensors"))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg_dict, f, indent=2)
    save_plain_tokenizer(tok, args.out)
    with open(os.path.join(args.out, "conversion.json"), "w") as f:
        json.dump({"source": args.model, "experts": K, "moe_intermediate_size": moe_inter,
                   "active_params_estimate": None, "router": "gate-mean (training-free)",
                   "assignment": args.assign}, f, indent=2)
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
    assigns = {}
    for i in range(layers):
        gate = sd[f"model.layers.{i}.mlp.gate_proj.weight"]
        assigns[i] = (cluster_channels(gate, K, moe_inter) if args.assign == "cluster"
                      else np.arange(inter).reshape(K, moe_inter))
    for e in range(K):
        if args.only_expert >= 0 and e != args.only_expert:
            continue
        bsd = {n: t for n, t in sd.items() if ".mlp." not in n}
        for i in range(layers):
            p = f"model.layers.{i}.mlp."
            ii = torch.as_tensor(assigns[i][e], dtype=torch.long)
            bsd[p + "gate_proj.weight"] = sd[p + "gate_proj.weight"].index_select(0, ii).to(torch.float16)
            bsd[p + "up_proj.weight"] = sd[p + "up_proj.weight"].index_select(0, ii).to(torch.float16)
            bsd[p + "down_proj.weight"] = sd[p + "down_proj.weight"].index_select(1, ii).to(torch.float16)
        if "lm_head.weight" in bsd and "model.embed_tokens.weight" in bsd:
            bsd["lm_head.weight"] = bsd["lm_head.weight"].clone()
        path = os.path.join(blob_dir, f"vt-expert-{e:02d}")
        os.makedirs(path, exist_ok=True)
        save_file(bsd, os.path.join(path, "model.safetensors"))
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(blob_cfg, f, indent=2)
        save_plain_tokenizer(tok, path)
        print("Saved blob", path, flush=True)
        if args.gguf_convert and args.quantize_bin:
            os.makedirs(args.gguf_out, exist_ok=True)
            f16 = os.path.join(args.gguf_out, f"vt-expert-{e:02d}-f16.gguf")
            q4 = os.path.join(args.gguf_out, f"vt-expert-{e:02d}-Q4_0.gguf")
            subprocess.run([sys.executable, args.gguf_convert, path,
                            "--outtype", "f16", "--outfile", f16], check=True)
            subprocess.run([args.quantize_bin, f16, q4, "Q4_0"], check=True)
            os.remove(f16)
            shutil.rmtree(path)
            print("Converted+deleted blob", e, flush=True)


if __name__ == "__main__":
    main()
