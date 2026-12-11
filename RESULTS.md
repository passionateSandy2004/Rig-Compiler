# Results

All numbers: one **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, 16 SMs, sm_86)**, Windows, torch 2.10 + CUDA 13.0, triton-windows 3.6, transformers 5.5.3, bf16 unless stated. Attention decode of **one layer**, batch 1 unless stated. Timings: median of 2 independent runs (each a median of many launches after a GPU warm-up); laptop clocks make single runs vary by up to 2–3×, so read ratios as ±30%.

Model configs: the official `config.json` of each model at a pinned revision (`aiec fetch`); weights are random (the kernels do not depend on weight values). Gemma2's config is the unsloth mirror of Google's (Google's repo is gated).

## 1. Correctness against the library's own attention module

`aiec compile` traces the transformers attention module, plans, generates the kernel and compares one decode step with the module's own output (before o_proj). Thresholds: fp32 5e-3, bf16 2e-2 (relative max error).

| model | attention features | cache per token per layer (bf16) | fp32 200 / 2048 tokens | bf16 200 / 2048 tokens |
|---|---|---|---|---|
| DeepSeek-V2-Lite | latent attention: caches 512 latent + 64 rope, value = latent | 1152 B | 1.4e-03 / 1.4e-03 | 3.7e-03 / 2.6e-03 |
| Qwen2.5-0.5B | GQA 14 q / 2 kv heads, biased k/v projections | 512 B | 1.3e-03 / 8.3e-04 | 4.4e-03 / 1.3e-03 |
| Qwen3-0.6B | GQA + per-head q/k RMSNorm | 4096 B | 1.6e-03 / 1.5e-03 | 3.6e-03 / 2.2e-03 |
| OLMo2-1B | MHA + full-width q/k RMSNorm | 8192 B | 1.7e-03 / 1.9e-03 | 2.9e-03 / 3.4e-03 |
| Gemma2-2B | GQA + score soft-capping (tanh, cap 50) | 4096 B | 1.3e-03 / 1.4e-03 | 3.3e-03 / 2.9e-03 |
| gpt-oss-20b | GQA + attention sinks (per-head extra logit); stress-tested with sinks at log(n)±2 | 2048 B | 1.2e-03 / 2.6e-03 | 2.0e-03 / 2.7e-03 |

Each feature check was shown to matter: with soft-capping switched off in the kernel the Gemma2 error is 0.81–0.93; with sinks off (sinks set to log(n)±2) the gpt-oss error is 0.21–0.31.

## 2. Against PyTorch on the same GPU (32k context)

Naive = PyTorch's fused SDPA (efficient kernel) over K/V expanded to every head; on Windows PyTorch has no flash backend. Library = the transformers module's own decode step.

| model | ours µs | naive µs | × naive | × library step | ours % of bandwidth |
|---|---|---|---|---|---|
| DeepSeek-V2-Lite | 301 | 2604 | 8.7× | 8.9× | 75% |
| Qwen2.5-0.5B | 126 | 1983 | 15.8× | 52× | 81% |
| Qwen3-0.6B | 834 | 2905 | 3.5× | 20× | 97% |
| OLMo2-1B | 1640 | 2887 | 1.8× | 1.8× | 99% |
| Gemma2-2B | 862 | 2921 | 3.4× | 8.4× | 94% |
| gpt-oss-20b | 440 | 5884 | 13.4× | 44× | 92% |

At 4k context the fixed launch/merge costs dominate for small caches (Qwen2.5 reaches 24% of bandwidth, DeepSeek 40%).

## 3. Against vLLM's Triton decode kernel (v0.35.0), batch 1

vLLM's own kernel (`third_party/vllm`), its paged layout (block 16), its split count swept 4–64 and the fastest kept. Same inputs; both checked against fp32 first. Bytes read are identical; the difference is bandwidth use. gpt-oss runs without sinks (the vLLM kernel has none).

| model | 4k: ours / vLLM µs | 16k | 32k | vLLM ÷ ours (4k / 16k / 32k) |
|---|---|---|---|---|
| DeepSeek-V2-Lite (MLA) | 45.0 / 168.9 | 132.4 / 333.4 | 247.5 / 559.7 | 3.76× / 2.52× / 2.26× |
| Qwen2.5-0.5B | 68.0 / 156.6 | 58.8 / 170.9 | 108.2 / 238.9 | 2.3× / 2.91× / 2.21× |
| Qwen3-0.6B | 107.7 / 273.3 | 417.4 / 562.8 | 897.8 / 989.3 | 2.54× / 1.35× / 1.1× |
| OLMo2-1B | 206.1 / 359.0 | 835.4 / 985.4 | 1840.0 / 1988.4 | 1.74× / 1.18× / 1.08× |
| Gemma2-2B (soft-cap) | 108.3 / 236.8 | 434.8 / 576.6 | 973.5 / 972.8 | 2.19× / 1.33× / 1.0× |
| gpt-oss-20b | 66.4 / 197.2 | 215.9 / 393.8 | 448.9 / 637.9 | 2.97× / 1.82× / 1.42× |

## 4. Many users at once (batched, paged)

B users with random contexts of 1k–8k tokens in one fragmented page pool (vLLM layout, block 16); one buffer read by both kernels. Split count swept 1–64 for both, fastest kept. vLLM ÷ ours (> 1: ours faster).

| model | 1 user | 4 users | 16 users | 64 users |
|---|---|---|---|---|
| DeepSeek-V2-Lite (MLA) | 1.1× | 2.16× | 1.64× | 1.05× |
| Qwen2.5-0.5B | 3.22× | 2.68× | 1.44× | 1.0× |
| Qwen3-0.6B | 1.9× | 1.15× | 1.06× | 0.9× |
| OLMo2-1B | 1.48× | 1.22× | 0.88× | 0.98× |
| Gemma2-2B (soft-cap) | 1.64× | 1.25× | 0.99× | 0.91× |
| gpt-oss-20b | 2.2× | 1.43× | 1.01× | 1.05× |

**vLLM is faster at 64 users on Qwen3, Gemma2 and OLMo2**, ties on Qwen2.5, and is about even at 16 users. Our tile model was fitted for batch 1 only. (DeepSeek 1 user: 63.7 / 169.6 / 74.3 µs over three runs for ours — the 1.1× above is the noisy middle run; the isolated rerun gave 1.93×.)

## 5. DeepSeek: generated kernel vs vLLM MLA path vs per-head K/V path

Same latent cache, one layer. vLLM MLA = vLLM's decode path reproduced op for op (query absorption bmm, concat, its MLA kernel with its own split rule, value up-projection bmm). Per-head K/V = how vLLM ran DeepSeek before MLA support: per-head K/V expanded into the cache (10240 B per token instead of 1152) and its ordinary attention kernel. Attention-kernel time, µs:

| case | ours | vLLM MLA | per-head K/V (vLLM before MLA support) |
|---|---|---|---|
| 1 user, 4k | 57.0 | 169.3 | 403.8 |
| 1 user, 16k | 152.5 | 299.5 | 1490.6 |
| 1 user, 32k | 302.6 | 443.9 | 2982.5 |
| 4 users | 151.1 | 324.2 | 1285.3 (error 2.5e-02, fails 2e-2) |
| 16 users | 622.0 | 975.8 | 6190.8 (error 2.7e-02, fails 2e-2) |
| 64 users | 3201.9 | 4299.2 | does not fit in 4 GB |

Users whose cache fits (4k context): this 4 GB card (3 GB cache budget) 2 with per-head K/V vs 23 with the latent cache; an 80 GB H100 (arithmetic only, not measured: 80 GB − 31 GB bf16 weights − 8 GB reserve) 35 vs 318. The compiler's plan matches vLLM's MLA design (query absorption, separate RoPE-key cache, value up-projection after the sum). In this test its kernel was faster at every size listed. Where vLLM's design is better: its merge kernel writes bf16 directly; ours writes fp32 and needs an extra cast.

Full tables, per-run numbers and methods: `benchmarks/` scripts reproduce every table (see README).
