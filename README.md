# bytes-first-compiler

A compiler that reads a model's attention code (Hugging Face transformers) and generates Triton decode-attention
kernels. It chooses what to cache so that each decode step reads the fewest bytes, checks the kernel against the
original module, and tunes tile sizes on the target GPU. It has no per-model code. It has been tested on six models
on one laptop GPU.

Intended use: an attention path for new architectures before hand-written kernels exist, which engine developers can
then improve or replace.

## Example: DeepSeek-V2-Lite (MLA)

DeepSeek-V2 uses Multi-head Latent Attention (MLA), designed by DeepSeek. Serving engines (SGLang, vLLM) added
hand-written MLA support with optimisations such as weight absorption. Given DeepSeek-V2-Lite's config, the compiler
chose the following plan. It matches the design used by existing MLA implementations. The compiler has
no MLA-specific code.

- **Cache:** the 512-wide latent plus a 64-wide rotated RoPE key, 1152 B per token per layer. The `transformers`
  module caches full per-head K/V, 10240 B.
- **Weight absorption:** `W_UK` is applied to the query instead of rebuilding every past key.
- **Separate RoPE cache:** the rotated position key is cached on its own, because the rotation cannot be absorbed.
- **Value projection outside the sum:** `W_UV` is applied once to the output, and the latent tile is reused as the
  value tile.

The kernel matches the `transformers` module: bf16 error 3.7e-3, against a 2e-2 limit. Compile time for this model was
about 45 s.

Measured on an RTX 3050 Laptop GPU (4 GB), bf16, attention only, one layer, one sequence:

| context | this kernel | vLLM MLA path |
|---|---|---|
| 4k | 57 µs | 169 µs |
| 32k | 303 µs | 444 µs |

Single runs on this GPU vary; treat ratios as ±30%. These are kernel timings, not serving throughput.

For reference:
- DeepSeek-V2 was published in May 2024 ([arXiv 2405.04434](https://arxiv.org/abs/2405.04434)).
- SGLang added MLA optimisations in v0.3, on 4 Sep 2024 ([LMSYS blog](https://lmsys.org/blog/2024-09-04-sglang-v0-3/)).
- vLLM added them in [v0.7.1](https://github.com/vllm-project/vllm/releases/tag/v0.7.1), in February 2025.

Step-by-step walkthrough: [docs/how-it-finds-mla.md](docs/how-it-finds-mla.md). Generated package:
[examples/deepseek_v2_lite/](examples/deepseek_v2_lite/).

## Using it for a new model

1. Run `aiec compile <model>/config.json`. Add `--explain` to print each decision (cache, product order, tiles).
2. The output package contains the kernel, `plan.json` and `report.json`, with the verification errors and timings.
3. The kernel can be used as an initial attention path. `codegen.emit_triton_paged` generates a paged, batched
   variant that reads vLLM's block-table cache layout; the benchmarks run it on a vLLM-style buffer.
4. Hand-tuned kernels can replace it later. It also serves as a correctness reference.

## Scope

- **Attention decode only.** No prefill, MLP/MoE or serving loop.
- **Tested on one RTX 3050 Laptop GPU.** Not measured on H100-class GPUs.
- **Large batches:** at 64 concurrent sequences, vLLM's kernel is faster on 3 of 6 models (Qwen3, Gemma2, OLMo2). At 16 it
  is faster on OLMo2. The time model was fitted for batch 1.

More: [LIMITATIONS.md](LIMITATIONS.md).

## How it works

```
config.json ──► 1. trace      run the library's own attention module on probes; record the maths it does
               2. plan       "bytes-first": choose which tensors to cache and how to order the products so a decode
                             step reads the fewest bytes
               3. kernel     emit a Triton split-K decode kernel for the plan; search tiles with a time model of this GPU
               4. verify     compare one decode step with the library module itself (fp32 and bf16, 200 and 2048 tokens)
               5. tune       time the best tile candidates on the GPU, keep the fastest correct one
```

There is no per-model code. The same pipeline handled all six models below. Soft-capping and sinks were each added once,
as general features.

## Quick start

```bash
pip install -e ".[test]"        # needs torch with CUDA; on Windows triton-windows is installed automatically
pytest                          # CPU tests run without a GPU (Triton interpreter); GPU tests skip without CUDA
aiec fetch qwen3_0_6b           # downloads ONLY config.json at a pinned revision -> configs_hub/
aiec compile configs_hub/qwen3_0_6b.json --no-speed      # trace -> plan -> kernel -> verify
aiec compile configs_hub/qwen3_0_6b.json                 # ... plus on-GPU tuning and timing
```

Each run writes `packages_auto/<model>/`: the generated kernel (`<model>.py`), `plan.json` and `report.json`
(every step, the verification errors and the timings). [examples/qwen3_0_6b](examples/qwen3_0_6b) and [examples/deepseek_v2_lite](examples/deepseek_v2_lite) show two.
Any decoder model whose attention the trace supports can be compiled: pass a `config.json` path, or a Hub id
with `--download`. Unsupported features stop the run with the operation named.

## Tested models

| model | attention features handled | cache per token per layer |
|---|---|---|
| DeepSeek-V2-Lite | latent attention: cache 512 latent + 64 rope, absorb weights into query/output | 1152 B |
| Qwen2.5-0.5B | grouped-query attention, biased projections | 512 B |
| Qwen3-0.6B | GQA + per-head q/k RMSNorm | 4096 B |
| OLMo2-1B | MHA + full-width q/k RMSNorm | 8192 B |
| Gemma2-2B | GQA + tanh score soft-capping | 4096 B |
| gpt-oss-20b | GQA + attention sinks | 2048 B |

All six pass verification against the transformers module (fp32 < 5e-3, bf16 < 2e-2).

## Measured results (details: [RESULTS.md](RESULTS.md))

All results: RTX 3050 Laptop GPU (4 GB), bf16, attention decode of one layer. Single runs vary; treat ratios as ±30%.

- **Against PyTorch** (fused SDPA on expanded K/V), 32k context, 1 sequence: 1.8× to 15.8× faster, at 75–99% of
  measured memory bandwidth.
- **Against vLLM's Triton decode kernel**, 1 sequence, 4k / 16k / 32k: from 1.0× (Gemma2 at 32k) to 3.8× faster
  (DeepSeek at 4k). Both kernels read the same bytes.
- **Several sequences at once** (paged cache, contexts of 1k–8k tokens): vLLM time ÷ our time. Above 1 means ours is
  faster; below 1 means vLLM is faster.

| model | 1 seq | 4 seqs | 16 seqs | 64 seqs |
|---|---|---|---|---|
| DeepSeek-V2-Lite | 1.1× (1.9× on rerun) | 2.16× | 1.64× | 1.05× |
| Qwen2.5-0.5B | 3.22× | 2.68× | 1.44× | 1.0× |
| Qwen3-0.6B | 1.9× | 1.15× | 1.06× | 0.9× |
| OLMo2-1B | 1.48× | 1.22× | 0.88× | 0.98× |
| Gemma2-2B | 1.64× | 1.25× | 0.99× | 0.91× |
| gpt-oss-20b | 2.2× | 1.43× | 1.01× | 1.05× |

At 64 sequences, vLLM's kernel is faster on Qwen3, OLMo2 and Gemma2, and the two are about equal on the others.
Our tile/time model was fitted for batch 1.

## Repository layout

| path | what |
|---|---|
| `src/bytesfirst/trace_frontend.py` | step 1: traces the transformers attention module into the compiler's IR |
| `src/bytesfirst/byte_compiler.py` | step 2: the bytes-first planner |
| `src/bytesfirst/codegen.py` | step 3: Triton code generation, tile search and time model; batched/paged variant |
| `src/bytesfirst/precompile.py` | tile safety net (compile, check shared memory/spills) and autotune candidates |
| `src/bytesfirst/gpu.py`, `gpu_bench.py` | measures this GPU (bandwidth, tensor-core rate) and timing helpers |
| `src/bytesfirst/cli.py` | the `aiec` command (steps 1–5) |
| `src/bytesfirst/models.py`, `refcheck.py` | hand-written reference designs, used only as test oracles |
| `tests/` | CPU tests (Triton interpreter) and GPU tests |
| `benchmarks/` | the comparisons in RESULTS.md (PyTorch, vLLM kernel, many users, DeepSeek layer) |
| `third_party/vllm/` | vLLM's decode kernel, unmodified, used only as a baseline (Apache-2.0) |

To reproduce RESULTS.md, run from the repository root: `aiec fetch`; then `aiec compile configs_hub/<m>.json --out packages_hub_speed`
for each model; then `python benchmarks/vllm_compare.py`, `bench_scale.py all`, `layer_compare.py`, `bench_baselines.py`.

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). `third_party/vllm` is vLLM's code under its own Apache-2.0 licence.
Model configs are not included; `aiec fetch` downloads them, and each one is under its model's own licence (Gemma2's config
is subject to Google's Gemma Terms of Use).
