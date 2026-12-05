# DiffuCoder-7B domain expert pack

Eight Q4_0 GGUF expert blobs sliced from `apple/DiffuCoder-7B-Instruct`, each
domain-tuned on the matching `distill/seeds/*.jsonl` set. Only **one** blob is
loaded on the Hexagon NPU at a time; the rest stay on UFS-backed storage.

Each blob keeps **all 28 layers**, the shared attention/embeddings, and one
disjoint 1/8 FFN channel slice. Nothing is layer-truncated. At Q4_0 a blob is
~1.4 GB, so one active expert stays inside the device RAM budget while the
other seven remain on flash. The original dense 7B Q4 checkpoint is ~4.6-4.8 GB
and cannot fit in a 2-3 GB pinned-NPU budget, which is why it is split this way.

`domains.json` maps each domain to its asset file and route keywords. Install
with:

```bash
cd "$HOME/npu-llm"
bash scripts/install-diffucoder-experts.sh
```

Then open `http://127.0.0.1:8080`. Routing is automatic and sticky: the active
expert stays resident across follow-ups and is hot-swapped when the topic
changes. Manual override is available from the model dropdown.

Note: blobs are exported as plain Qwen2 causal GGUFs so the existing
`llama-server --device HTP0` path can run them. DiffuCoder's native masked
diffusion sampling is CPU-only in llama.cpp and is intentionally not used here.
