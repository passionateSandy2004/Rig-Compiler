# Vendored vLLM kernel (comparison baseline only)

- Origin: https://github.com/vllm-project/vllm, tag **v0.35.0**
- File: `vllm/v1/attention/ops/triton_decode_attention.py` → `triton_decode_attention.py`, **unmodified**.
- Licence: Apache-2.0, `LICENSE` in this folder (vLLM's licence file, unchanged).

The file imports a few vLLM modules. `benchmarks/vllm_compare.py` installs minimal stand-ins for them before
importing the file. Nothing in the kernel itself is changed:

| vLLM import | stand-in |
|---|---|
| `vllm.platforms.current_platform` | `is_rocm() -> False`, `is_xpu() -> False` (NVIDIA path) |
| `vllm.triton_utils` (`triton`, `tl`, `use_tensor_descriptor`, `tensor_descriptor_compatible`) | the real `triton` / `triton.language`; tensor descriptors off (they are only used on Intel XPU) |
| `vllm.model_executor.warmup.jit_warmup_triton_helper.triton_kernel_dispatcher_with_warmup` | a decorator that launches `kernel[grid](**kwargs)` exactly as the wrapped function returns them (no ahead-of-time warmup) |
| `WarmupChoices`, `TritonWarmupTensor`, `DispatchSpec` | placeholders; only the unused warmup helpers touch them |

`benchmarks/layer_compare.py` also reproduces vLLM's MLA query absorption and value up-projection (`torch.bmm`
calls) from `vllm/model_executor/layers/attention/mla_attention.py` and the split rule from
`vllm/v1/attention/backends/mla/triton_mla.py` (both at v0.35.0). Those two files are not included; the
reproduced lines are cited in that script's docstring.
