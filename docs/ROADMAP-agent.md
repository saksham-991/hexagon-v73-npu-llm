# Roadmap: verified agentic stack, then speed

Ordered, gated plan. Each gate must pass before the next starts.

## Gate 1 - Search
- [x] Multi-source search with relevance validation (rarest query term)
- [x] Parallel page reading, boilerplate stripping, relevant-sentence extraction
- [x] Agentic research loop (model-driven queries, no fixed count, no-progress cutoff)
- [x] Evidence ledger capped (~7K chars) for a 16K context
- [x] Fail-safe compaction (summarize -> truncate, never dies at the wall)
- [x] Ranking verified: "latest Termux release" -> v0.119.0-beta.3 (2025-05-22), stable v0.118.3

## Gate 2 - CLI agent + tool calling
- [ ] Official Claude Code CLI wired to LFM3 via a local Anthropic->OpenAI shim, no sign-in
- [ ] Minimal tool schema (no MCP, no auto project context)
- [ ] Tool calling tested end-to-end: write file, edit file, run shell, read output
- [ ] Sandbox mission completed and verified in ~/agent-sandbox

## Gate 3 - NPU execution under load
- [ ] LFM3 on HTP0, HMX enabled (MM_SELECT unset)
- [ ] RAM at 16K context <= 3.0-3.5 GB total (engine + UI + shim)
- [ ] No OOM while search + CLI + tool calls run together

## Gate 4 - Backup
- [ ] Tag/commit the working state and copy the runtime + configs to a backup dir

## Gate 5 - Speed (decode around the memory wall)
Measured: prefill ~620 t/s (b1024), decode ~26 t/s at Q8_0.
Decode bandwidth: 1.8 GB x 26 = ~47 GB/s of a 60 GB/s LPDDR5X ceiling (~78%).
Ideas to iterate (never stop at "impossible"):
- [ ] Q4_0 weights (halves bytes/token) with quality eval before/after
- [ ] KV cache size/type at 16K; measure per-token KV reads
- [ ] Batch/ub/thread/queue matrix (already partially done)
- [ ] HTP kernel rebuild via GitHub Actions (build-hexagon.yml) with tuned flags
- [ ] Verify RAM stays <= 3.5 GB at 16K for every variant
