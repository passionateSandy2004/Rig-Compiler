"""Ours vs vLLM's Triton decode-attention kernel (third_party/vllm/triton_decode_attention.py, vLLM v0.35.0, Apache-2.0;
originally SGLang/LightLLM). Same random bf16 inputs for both, batch 1, one new token, n past tokens.

vLLM side: its paged cache layout with page size 16 (vLLM's default block size): k_buffer [pages, 16, kv_heads, Lk],
v_buffer likewise (MLA: v_buffer = k_buffer[..., :kv_lora_rank], is_mla=True); num_kv_splits swept over
4..64 and the fastest kept (generous to vLLM). Soft-capping via its logit_cap. It has no sinks: for gpt-oss both
kernels run WITHOUT sinks (ours with a -inf sink logit, i.e. no contribution).
Ours: the kernel compiled from the downloaded config, at the tile the on-GPU autotune picked (packages_hub_speed).
Both outputs are checked against an fp32 reference and against each other (bf16 threshold 2e-2) before timing.
Layout conversion is not timed for either side. Writes vllm_compare.json.

Stubs (vLLM-only imports the kernel file needs; recorded here): vllm.platforms.current_platform (not ROCm, not
XPU); vllm.triton_utils (real triton / triton.language; tensor descriptors off); the warmup dispatcher decorator
(launches kernel[grid](**kwargs) exactly as returned by the wrapped function; no pre-compilation warmup);
WarmupChoices / TritonWarmupTensor (only used by the unused warmup helpers)."""
import json, os, statistics, sys, types
import numpy as np
import torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root: configs_hub/, packages_hub_speed/, gpu_desc.json, results
os.makedirs(os.path.join(HERE, ".tmp"), exist_ok=True)
os.environ.setdefault("AIE_GPU_DESC", os.path.join(HERE, "gpu_desc.json"))

# ---- minimal stubs for the vLLM-only imports of the kernel file
import triton, triton.language as tl
def _mod(name, **kw):
    m = types.ModuleType(name); m.__dict__.update(kw); sys.modules[name] = m; return m
def _dispatcher(kernel, warmup_inputs):
    def wrap(fn):
        def run(*a, **k):
            grid, kw = fn(*a, **k)
            return kernel[grid](**kw)
        return run
    return wrap
_mod("vllm"); _mod("vllm.model_executor"); _mod("vllm.model_executor.warmup")
_mod("vllm.model_executor.warmup.jit_warmup", WarmupChoices=lambda *a: a)
_mod("vllm.model_executor.warmup.jit_warmup_triton_helper", DispatchSpec=tuple, TritonWarmupTensor=lambda *a, **k: None,
     triton_kernel_dispatcher_with_warmup=_dispatcher)
_mod("vllm.platforms", current_platform=types.SimpleNamespace(is_rocm=lambda: False, is_xpu=lambda: False))
_mod("vllm.triton_utils", tl=tl, triton=triton, tensor_descriptor_compatible=lambda *a: False, use_tensor_descriptor=lambda: False)
sys.path.insert(0, os.path.join(HERE, "third_party", "vllm"))
import triton_decode_attention as vk

from bytesfirst import trace_frontend as tf
from bytesfirst.byte_compiler import compile_model
from bytesfirst.codegen import spec_from_plan, emit_triton, launch_args, TileConfig, _p2
import importlib.util

dev = "cuda"
BW = json.load(open(os.path.join(HERE, "gpu_desc.json")))["hbm_bw"] / 1e9
PAGE = 16


def timeit(fn, reps=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(3):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(reps):
            fn()
        e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000 / reps)
    return statistics.median(ts)


def warm_gpu(ms=300):
    """Busy the GPU so clocks are at boost before timing (laptop GPUs idle-clock otherwise)."""
    x = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    while True:
        for _ in range(20):
            x = (x @ x).clamp_(-1, 1)
        e.record(); torch.cuda.synchronize()
        if s.elapsed_time(e) > ms:
            return


def load_kernel(spec, name):
    path = os.path.join(HERE, ".tmp", f"vc_{name}.py")
    open(path, "w").write(emit_triton(spec, f"vc_{name}"))
    sp = importlib.util.spec_from_file_location(f"vc_{name}", path)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return getattr(m, f"vc_{name}_partial"), getattr(m, f"vc_{name}_combine")


def compare(slug):
    rep = json.load(open(os.path.join(HERE, "packages_hub_speed", slug, "report.json")))
    cfg, meta = tf.load_config(os.path.join(HERE, "configs_hub", f"{slug}.json"))
    attn, rot, _ = tf.build_module(cfg, meta["layer"])
    ir = tf.build_ir(tf.trace_structure(attn, rot), slug)
    spec = spec_from_plan(ir.model, compile_model(ir.model, 32768)[0])
    if spec.shape != "uniform":
        raise RuntimeError("harness handles the uniform kernel shape only")
    part, kern = load_kernel(spec, slug)
    H, G = spec.heads, spec.groups
    widths = [w for _, w in spec.score_parts]
    mla = spec.value_reuses_part is not None
    dv = spec.value_width
    cap = spec.softcap or 0.0
    scale = spec.scale
    out = dict(heads=H, kv_heads=G, score_widths=widths, value_width=dv, latent=mla, softcap=cap, sinks_in_model=spec.sinks, n={})
    for n in (4096, 16384, 32768):
        tiles = rep["steps"]["speed"].get(str(n), rep["steps"]["speed"]["32768"])["tiles"]
        tc = TileConfig(**{k: tiles.get(k, 0) for k in TileConfig.__dataclass_fields__})
        g = torch.Generator(device=dev).manual_seed(n)
        # logical inputs: query parts per head and cache parts per kv group
        Qp = [torch.randn(H, w, device=dev, dtype=torch.bfloat16, generator=g) for w in widths]
        Cp = [torch.randn(G, n, w, device=dev, dtype=torch.bfloat16, generator=g) for w in widths]
        if mla:
            V = Cp[spec.value_reuses_part]
            extra = []
        else:
            V = torch.randn(G, n, dv, device=dev, dtype=torch.bfloat16, generator=g)
            extra = [V]
        hpg = H // G
        # fp32 reference
        s = sum(torch.einsum("hw,hnw->hn", q.float(), c.float().repeat_interleave(hpg, 0)) for q, c in zip(Qp, Cp)) * scale
        if cap:  # our front end folds 1/cap into `scale`: scores = cap * tanh(scale * q.k)
            s = cap * torch.tanh(s)
        ref = torch.einsum("hn,hnd->hd", torch.softmax(s, -1), V.float().repeat_interleave(hpg, 0))
        # ours
        S = tc.SPLITS
        MidO = torch.zeros(H, S, _p2(dv), device=dev); MidM = torch.zeros(H, S, device=dev); MidL = torch.zeros(H, S, device=dev)
        Out = torch.zeros(H, _p2(dv), device=dev)
        Sink = (torch.full((H,), -1e30, device=dev),) if spec.sinks else ()
        grid, ints, consts, opts = launch_args(spec, tc, n)
        def ours():
            part[grid](*Qp, *Cp, *extra, MidO, MidM, MidL, *ints, float(scale), **consts, **opts)
            kern[(H,)](MidO, MidM, MidL, Out, *Sink, DV=_p2(dv), SPLITS=S)
        ours(); torch.cuda.synchronize()
        o_ours = Out[:, :dv].clone()
        # vLLM: paged layout [pages, 16, kv_heads, D]
        if mla:
            # vLLM's latent cache row = [latent (the value part) | rope part]
            order = [spec.value_reuses_part] + [i for i in range(len(widths)) if i != spec.value_reuses_part]
            kbuf = torch.cat([Cp[i] for i in order], -1).permute(1, 0, 2).reshape(n // PAGE, PAGE, G, -1).contiguous()
            vbuf = kbuf[..., :dv]
            qv = torch.cat([Qp[i] for i in order], -1)[None].contiguous()
        else:
            kbuf = Cp[0].permute(1, 0, 2).reshape(n // PAGE, PAGE, G, -1).contiguous()
            vbuf = V.permute(1, 0, 2).reshape(n // PAGE, PAGE, G, -1).contiguous()
            qv = Qp[0][None].contiguous()
        req = torch.arange(n // PAGE, device=dev, dtype=torch.int32)[None]
        seq = torch.tensor([n], device=dev, dtype=torch.int32)
        o_v = torch.empty(1, H, dv, device=dev, dtype=torch.bfloat16); lse = torch.empty(1, H, device=dev)
        v_scale = scale * cap if cap else scale  # vLLM computes cap * tanh(sm_scale * q.k / cap)
        best = None
        for splits in (4, 8, 16, 32, 64):
            logits = torch.empty(1, H, splits, dv + 1, device=dev)
            f = lambda: vk.decode_attention_fwd(qv, kbuf, vbuf, o_v, lse, req, seq, logits, splits, v_scale, PAGE, cap, is_mla=mla)
            f(); torch.cuda.synchronize()
            ev = float((o_v[0].float() - ref).abs().max() / ref.abs().max())
            t = timeit(f)
            if ev < 2e-2 and (best is None or t < best[0]):
                best = (t, splits, f, ev)
        eo = float((o_ours.float() - ref).abs().max() / ref.abs().max())
        f_v = best[2]; f_v(); torch.cuda.synchronize()
        e_ov = float((o_ours.float() - o_v[0].float()).abs().max() / ref.abs().max())
        warm_gpu()
        t_o, t_v = [], []
        for _ in range(2):  # interleaved so clock drift hits both sides equally
            t_o.append(timeit(ours)); t_v.append(timeit(f_v))
        # each program reads its group's whole slice: total = cache bytes x programs per group
        bytes_ours = (sum(c.numel() for c in Cp) + (0 if mla else V.numel())) * 2 * grid[0] // G
        # vLLM grouped kernel: programs per kv head = cdiv(heads per group, 16); MHA kernel: one program per head
        bytes_v = (kbuf.numel() + (0 if mla else vbuf.numel())) * 2 * (-(-hpg // 16) if hpg > 1 else 1)
        mo, mv = statistics.median(t_o), statistics.median(t_v)
        out["n"][str(n)] = dict(ours_us=round(mo, 1), ours_runs=[round(x, 1) for x in t_o], vllm_us=round(mv, 1),
                                vllm_runs=[round(x, 1) for x in t_v], vllm_splits=best[1], ratio=round(mv / mo, 2),
                                ours_MB=round(bytes_ours / 1e6, 2), vllm_MB=round(bytes_v / 1e6, 2),
                                ours_pct_bw=round(100 * bytes_ours / (mo * 1e-6) / 1e9 / BW), vllm_pct_bw=round(100 * bytes_v / (mv * 1e-6) / 1e9 / BW),
                                err_ours=eo, err_vllm=best[3], err_ours_vs_vllm=e_ov, tiles=tiles)
        print(slug, n, out["n"][str(n)]["ours_us"], "vs vLLM", out["n"][str(n)]["vllm_us"], f"(splits {best[1]})",
              "errors", f"{eo:.1e} {best[3]:.1e} {e_ov:.1e}", flush=True)
        del Qp, Cp, V, kbuf, vbuf; torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    models = sys.argv[1:] or ["deepseek_v2_lite", "qwen2_5_0_5b", "qwen3_0_6b", "olmo2_1b", "gemma2_2b", "gpt_oss_20b"]
    path = os.path.join(HERE, "vllm_compare.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for m in models:
        try:
            res[m] = compare(m)
        except Exception as e:
            import traceback; traceback.print_exc()
            res[m] = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
        json.dump(res, open(path, "w"), indent=1)
