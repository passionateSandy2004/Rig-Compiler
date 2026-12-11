"""Run the compiler's generated Triton kernels on a real GPU (NVIDIA via CUDA, AMD via ROCm).

  1. Describe this GPU as numbers (read from the driver; HBM bandwidth measured with a copy).
  2. For each model: plan -> kernel spec -> tile search for THIS GPU -> Triton source.
  3. Autotune: time the top tile candidates on the device, keep the fastest correct one.
  4. Correctness: fp32 and bf16 inputs against the fp64 reference (200 and 2048 tokens).
  5. Speed at 4k and 32k context: generated kernel vs a naive engine that caches expanded K/V
     (what engines did before hand-written support existed), as time and achieved bandwidth.
Writes gpu_results.json and the generated packages under packages_gpu/.
Requires: torch with CUDA or ROCm, triton (on Windows: the triton-windows package)."""
import os, sys, json, math, time, importlib.util, statistics
HERE = os.getcwd()  # inputs/outputs (gpu_desc.json, packages, results) live in the working directory
import numpy as np
import torch
from .byte_compiler import compile_model
from .codegen import (spec_from_plan, search_tiles, emit_triton, run_compiled, Unsupported, _p2, TileConfig,
                     launch_args, cache_slices)
from .models import deepseek_mla, latent_coupled_rope, gqa
from .refcheck import Env, reference

dev = torch.device("cuda")
props = torch.cuda.get_device_properties(0)


def measure_bw():
    # [local change] 256 MiB -> 64 MiB per buffer: this Windows machine is commit-limited (~1.8 GB free
    # system commit, C: drive full so the pagefile cannot grow) and the 2x256 MiB copy hit CUDA OOM.
    # 64 MiB is still 32x the RTX 3050's 2 MiB L2, so it still measures DRAM bandwidth.
    x = torch.empty(64 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
    y = torch.empty_like(x)
    for _ in range(3):
        y.copy_(x)
    torch.cuda.synchronize()
    ts = []
    for _ in range(10):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); y.copy_(x); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) / 1e3)
    return 2 * x.numel() * 4 / statistics.median(ts)


bw = measure_bw()
# [local change] give the copy buffers back to the driver: on this commit-limited machine ptxas (run by Triton
# as a child process) failed with "Memory allocation failure" while torch still held them.
torch.cuda.empty_cache()
smem = getattr(props, "shared_memory_per_block_optin", 0) or getattr(props, "shared_memory_per_multiprocessor", 48 * 1024)
# [local change] the GPU description is measured once and saved to gpu_desc.json, so precompile.py (which runs
# without torch, see its docstring) picks exactly the same tiles. AIE_GPU_DESC=<file> reuses a saved one;
# AIE_DESCRIBE_ONLY=1 stops after saving.
_desc = os.environ.get("AIE_GPU_DESC")
if _desc and os.path.exists(_desc):
    GPU = json.load(open(_desc))
    GPU["note"] = f"description loaded from {os.path.basename(_desc)} (measured earlier on this GPU by this script)"
else:
    # [option b] measured compute instead of the hard-coded tc_flops=50e12: tensor-core tl.dot rate for bf16 and
    # fp32 inputs (decode-like [16 x 128] @ [128 x 64] tiles) and the CUDA-core FMA rate; median of 3 runs each.
    from . import gpu_bench as gpu_bench
    sms = props.multi_processor_count
    tc_bf16 = statistics.median(gpu_bench.dot_rate(torch.bfloat16, sms) for _ in range(3))
    tc_fp32 = statistics.median(gpu_bench.dot_rate(torch.float32, sms) for _ in range(3))
    fma = statistics.median(gpu_bench.fma_rate(sms) for _ in range(3))
    torch.cuda.empty_cache()
    GPU = dict(name=props.name, sms=sms, smem_per_sm=int(smem),
               regs_per_sm=int(getattr(props, "regs_per_multiprocessor", 65536)) * 4,
               hbm_bw=bw, tc_flops=tc_bf16, tc_flops_bf16=tc_bf16, tc_flops_fp32=tc_fp32, fma_flops=fma,
               min_dot=16, vendor="amd" if torch.version.hip else "nvidia",
               total_memory_gb=round(props.total_memory / 1e9, 1),
               measured="hbm_bw: 64 MiB copy; tc_flops_*: Triton tl.dot chain (fp32 = TF32 tensor cores, "
                        "Triton default); fma_flops: fp32 FMA chain")
    json.dump(GPU, open(os.path.join(HERE, "gpu_desc.json"), "w"), indent=1)
print("GPU description:", json.dumps(GPU))
if os.environ.get("AIE_DESCRIBE_ONLY"):
    sys.exit(0)


def load(path, name):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return getattr(m, f"{name}_partial"), getattr(m, f"{name}_combine")


class RandEnv(Env):
    """Random caches of the right shapes, for timing at long context (no reference needed)."""
    def __init__(self, model, n):
        # [local change] skip Env's random hidden states h: unused for random caches, and at 32k tokens
        # x 7168 dims they are a 1.9 GB fp64 array this memory-limited machine cannot hold.
        dict.__init__(self)
        self.model, self.n, self.h, self.memo = model, n, None, {}

    def __missing__(self, name):
        if name.startswith("cache:"):
            node = name[6:].partition(".")[0]
            # [option b] every slice of a node got the same values before (same seed); now they share one array
            if ("rand", node) not in self.memo:
                self.memo[("rand", node)] = np.random.default_rng(1).standard_normal(
                    (self.n, self.model.nodes[node].rows, 1)).astype(np.float32)
            v = self.memo[("rand", node)]
            self[name] = v
            return v
        return super().__missing__(name)


def mk(dt):
    return (lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev, dt)), (lambda t: t.float().cpu().numpy())


f32_make, getter = mk(torch.float32)
bf16_make, _ = mk(torch.bfloat16)


def stack_on_device(dt):
    """[option b] [slices, n, width] device tensor filled slice by slice (no host-side stacked copy)."""
    def f(arrs):
        out = None
        for i, a in enumerate(arrs):  # one host slice alive at a time
            if out is None:
                out = torch.empty((len(arrs),) + a.shape, dtype=dt, device=dev)
            out[i].copy_(torch.from_numpy(np.ascontiguousarray(a)))
        return out
    return f


def time_fn(fn, reps=50):
    # [option b] warm up for at least 0.3 s (not 5 calls): the laptop GPU ramps its clocks from idle,
    # which made the short 4096-token timings vary 3x between runs before.
    t0 = time.time()
    while time.time() - t0 < 0.3:
        fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)  # microseconds


def naive_engine(model, n, dt=torch.bfloat16):
    """Baseline: cache fully expanded per-head K and V (what engines do without hand-written support)."""
    H = model.heads
    dk = sum(q.cols for q, _ in model.score_terms(0))
    vw = model.nodes[model.out_node].rows
    kv_heads = len({model.nodes[model.out_node].slice(h) for h in range(H)}) if model.nodes[model.out_node].slice(0) is not None else 1
    q = torch.randn(1, H, 1, dk, device=dev, dtype=dt)
    k = torch.randn(1, kv_heads, n, dk, device=dev, dtype=dt)
    v = torch.randn(1, kv_heads, n, vw, device=dev, dtype=dt)
    if kv_heads != H:
        k = k.repeat_interleave(H // kv_heads, 1); v = v.repeat_interleave(H // kv_heads, 1)
    fn = lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v)
    return fn, (k.numel() + v.numel()) * k.element_size()


def kernel_bytes(model, spec, cfg, n, elem=2):
    """Bytes the generated kernel reads from the caches: shared slices once per program along the heads,
    per-head slices once per head; and the size of the caches stored once per distinct slice."""
    grid, _, _, _ = launch_args(spec, cfg, n)
    H = model.heads
    widths = [w for _, w in spec.score_parts] + ([] if spec.value_reuses_part is not None else [spec.value_width])
    read = stored = 0
    for (b, share), w in zip(cache_slices(model, spec), widths):
        stored += n * w * elem * (H // share)
        read += n * w * elem * (H if (spec.shape == "mixed" and share == 1) else grid[0])
    return read, stored


def speed_at(model, plan, spec, best, top, kern, n, repeats=3):
    """Autotune the top tile candidates at context n and time them against the naive engine.
    [local change] the original loop body, moved into a function so an OOM can be retried at a smaller n.
    Candidate failures are recorded; if every candidate fails, the last error is raised (not timed as inf).
    [option b] the fastest candidate and the naive engine are then each timed `repeats` more times
    (independent 50-rep medians); the median and the spread (min-max) are reported."""
    env = RandEnv(model, n)
    tried, errors = [], []
    launches = {}
    layouts = {}  # caches laid out once and shared by every candidate tile
    for cfg in top:
        try:
            launch, bufs = run_compiled(model, plan, spec, cfg, env, kern, n, make=f32_make, get=getter,
                                        make_in=bf16_make, launch_only=True, make_stack=stack_on_device(torch.bfloat16),
                                        layouts=layouts)
            tried.append((time_fn(launch), cfg))
            launches[id(cfg)] = (launch, bufs)
        except Exception as e:
            errors.append(e)
            tried.append((float("inf"), cfg))
            torch.cuda.empty_cache()
        if len(launches) > 1:  # keep only the current best's buffers alive
            keep = id(min(((t, c) for t, c in tried if id(c) in launches), key=lambda x: x[0])[1])
            for k in [k for k in launches if k != keep]:
                del launches[k]
            torch.cuda.empty_cache()
    if all(math.isinf(t) for t, _ in tried):
        raise errors[-1]
    t_first, cfg_best = min(tried, key=lambda x: x[0])
    launch, bufs = launches[id(cfg_best)]
    gen_ts = [t_first] + [time_fn(launch) for _ in range(repeats - 1)]
    del env, launch, bufs, launches, layouts
    gc.collect(); torch.cuda.empty_cache()
    read_b, stored_b = kernel_bytes(model, spec, cfg_best, n)
    fn, naive_bytes = naive_engine(model, n)
    naive_ts = [time_fn(fn) for _ in range(repeats)]
    del fn
    gc.collect(); torch.cuda.empty_cache()
    t_best, t_naive = statistics.median(gen_ts), statistics.median(naive_ts)
    out = dict(generated_us=round(t_best, 1), generated_us_spread=[round(min(gen_ts), 1), round(max(gen_ts), 1)],
               tiles=dict(HB=cfg_best.HB, BLOCK_N=cfg_best.BLOCK_N, SPLITS=cfg_best.SPLITS, num_warps=cfg_best.num_warps,
                          num_stages=cfg_best.num_stages, BLOCK_D=cfg_best.BLOCK_D),
               predicted_tiles=dict(HB=best.HB, BLOCK_N=best.BLOCK_N, SPLITS=best.SPLITS, num_warps=best.num_warps,
                                    num_stages=best.num_stages, BLOCK_D=best.BLOCK_D),
               predicted_us=round(cfg_best.est_us * n / 32768, 1),
               cache_MB_read_once=round(stored_b / 1e6, 1), kernel_MB_read=round(read_b / 1e6, 1),
               naive_expanded_kv_us=round(t_naive, 1), naive_us_spread=[round(min(naive_ts), 1), round(max(naive_ts), 1)],
               naive_cache_MB=round(naive_bytes / 1e6, 1),
               speedup_vs_naive=round(t_naive / t_best, 2),
               generated_GBps=round(read_b / (t_best * 1e-6) / 1e9, 1),
               naive_GBps=round(naive_bytes / (t_naive * 1e-6) / 1e9, 1))
    out["autotune"] = [dict(HB=c.HB, BLOCK_N=c.BLOCK_N, SPLITS=c.SPLITS, num_warps=c.num_warps, num_stages=c.num_stages,
                            BLOCK_D=c.BLOCK_D, predicted_us=round(c.est_us * n / 32768, 1),
                            measured_us=None if math.isinf(t) else round(t, 1)) for t, c in tried]
    failed = [f"HB={c.HB},BLOCK_N={c.BLOCK_N},SPLITS={c.SPLITS},w={c.num_warps},s={c.num_stages}" for t, c in tried if math.isinf(t)]
    if failed:
        out["tile_candidates_failed"] = dict(configs=failed, last_error=str(errors[-1])[:300])
    return out


import copy, gc


def trim_env(model, plan, spec, env):
    """[local change] After the reference is computed, keep only what the compiled path reads (the cached
    per-token tensors and the weights in the query/output prep) and drop the rest: rotation tables and
    per-head tensors only the naive reference used. Values are unchanged; this only lowers peak host memory
    (the coupled-RoPE check at 2048 tokens otherwise does not fit this machine's free memory)."""
    for b, share in cache_slices(model, spec):
        for g in range(model.heads // share):
            sl = model.nodes[b].slice(g * share)
            env[f"cache:{b}" + ("" if sl is None else f".{sl}")]  # materialise (from memo) before trimming
    used = {x.name for h in range(model.heads) for f, _ in plan.score_chains[h] for x in f[:-1]}
    used |= {x.name for h in range(model.heads) for x in plan.out_chains[h][0]}
    for k in [k for k in env if k.startswith("R") and k not in used]:
        del env[k]
    env.memo.clear()
    gc.collect()
_fit = os.environ.get("AIE_TILE_FIT", os.path.join(HERE, "tile_fit.json"))
TILE_FIT = json.load(open(_fit)) if os.path.exists(_fit) else None
