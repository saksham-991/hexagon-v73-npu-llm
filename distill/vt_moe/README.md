# VibeThinker-3B → FFN expert slices (MoE)

This converts **WeiboAI/VibeThinker-3B itself** into a Qwen2-MoE model. No
other model is substituted: every expert weight comes from VibeThinker's own
FFN matrices.

## How it works

VibeThinker-3B: 36 layers, hidden 2048, FFN intermediate 11008, tied embedding.

- Attention + embeddings (~0.65B params) stay shared.
- Each layer's `gate_proj`, `up_proj` [11008, 2048] and `down_proj` [2048, 11008]
  are split into `K` disjoint expert slices. By default channels are grouped by
  **gate-weight cosine similarity** (8 k-means iterations), so each expert holds
  channels that respond to the same input directions — concentrated rather than
  a diluted contiguous range. Clusters are balanced to equal size for GGUF.
  Use `--assign contiguous` to compare against plain sequential slices.
- With `num_experts_per_tok = 1`, inference reads only one slice per token.

| K | moe_intermediate | FFN active | total active (approx) |
|---|---|---|---|
| 8 | 1376 | 0.30B | 0.95B |
| 16 | 688 | 0.15B | 0.80B |
| 32 | 344 | 0.08B | 0.73B |

The 0.65B shared floor (embedding + attention) is unavoidable for this
architecture — 0.5B active is not reachable without a different base model.

The router is **training-free** in this first build: its weight vector for each
expert is the mean of that expert's `gate_proj` rows, so a hidden state that
strongly activates an expert's gate channels scores highly for it. This is a
sane initialization, not a trained router. Quality will be below the dense
model; the purpose of this build is to prove the HTP0 MoE path and measure the
real speedup.

## Build

Trigger `.github/workflows/build-vt-moe.yml` (or run locally on a machine with
~16 GB RAM). It:
1. loads VibeThinker-3B in fp16,
2. writes a Qwen2-MoE checkpoint with sliced experts + gate-mean routers,
3. converts it with llama.cpp b12905's `convert_hf_to_gguf.py`,
4. quantizes to Q4_0 and uploads it as `vibe-moe-Q4_0`.

## Test on the tablet

Put the GGUF in `~/npu-runtime/models`, select it in the UI header, and check:

```
grep -i 'MUL_MAT_ID\|expert\|moe' ~/npu-runtime/server.log
bash ~/npu-bench.sh 8090
```

`ggml-hexagon` implements `HTP_OP_MUL_MAT_ID`, so expert matmuls should stay on
HTP0. If they fall back to CPU, the log will show it and decode will be slow.
