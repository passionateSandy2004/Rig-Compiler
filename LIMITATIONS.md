# Current scope and known gaps

What has been measured so far, and where engine teams would build on top. Please keep these in mind when quoting numbers.

- **One small GPU.** Every number comes from an RTX 3050 Laptop GPU (4 GB, 16 SMs) on Windows. Nothing was measured on
  A100/H100-class GPUs. The H100 "users per GPU" figures in RESULTS.md are arithmetic from cache sizes, not measurements.
- **Attention decode only.** The compiler generates the attention part of a decode step. It does not generate prefill,
  MLPs/MoE or sampling, and it is not a serving system (no scheduler, continuous batching, CUDA graphs or multi-GPU).
- **Random weights, real shapes.** Models are built from their official configs with random weights. Kernel speed does not
  depend on weight values, but no end-to-end text generation was run.
- **Comparisons are kernel to kernel.** vLLM was compared through its Triton decode kernel run standalone (full vLLM is
  Linux-only). FlashAttention-2 (no official Windows wheel), FlashMLA (Hopper only) and FlashInfer (Linux only) could not
  be run, so the strongest production kernels were **not** compared.
- **Large batches.** The tile/time model was fitted for batch 1. At 64 concurrent users vLLM's kernel is faster on 3 of 6
  models.
- **Noise.** Laptop GPU clocks vary. Batch-1 timings moved by up to 2–3× between runs; treat ratios as ±30%.
- **Supported attention.** Uniform or mixed head sharing, latent caches with weight absorption, q/k norms, soft-capping,
  sinks. The tracer stops, naming the operation, on anything else (e.g. sliding-window layers are checked; sparse/top-k
  attention such as DeepSeek-V3.2's indexer is not supported).
- **Known design gap.** The merge step writes fp32 and needs a cast; vLLM's writes bf16 directly.
- **Memory.** On a 4 GB card some 32k-context checks ran at 16k (recorded in the reports).
- **Narrow widths.** On the GPU, every cached part must be at least 16 wide (Triton's tensor-core `tl.dot` needs K ≥ 16).
  Real models use 64 or more. Triton's CPU interpreter does not enforce this.
