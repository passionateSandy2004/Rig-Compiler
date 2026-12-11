"""Production-style baselines available on this machine without downloading code: PyTorch's fused SDPA kernels
(flash = FlashAttention-2 code inside PyTorch; efficient = memory-efficient attention), forced, with enable_gqa so
K/V are NOT expanded (the way vLLM/SGLang read a GQA cache). For latent attention (DeepSeek-V2-Lite) the stand-in is
the "absorbed" form production engines use on non-Hopper GPUs: one shared latent cache (512 + 64 rope) read by all heads.

Each baseline is checked against an fp32 math reference on the same inputs (bf16 threshold 2e-2) before timing.
Shapes come from the downloaded configs' compiled plans (packages_hub_speed/*/report.json + configs_hub/*.json).
Writes baselines.json. Not covered: soft-capping (Gemma2) and sinks (gpt-oss) — PyTorch SDPA has neither, so those
baselines do slightly less work than the model needs."""
import json, os, statistics, sys, time
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root: configs_hub/, packages_hub_speed/, gpu_desc.json, results
os.makedirs(os.path.join(HERE, ".tmp"), exist_ok=True)
dev = "cuda"


def timeit(fn, reps=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t = []
    for _ in range(3):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(reps):
            fn()
        e.record(); torch.cuda.synchronize()
        t.append(s.elapsed_time(e) * 1000 / reps)
    return statistics.median(t)


def shapes(slug):
    c = json.load(open(os.path.join(HERE, "configs_hub", f"{slug}.json")))
    H = c["num_attention_heads"]
    if c.get("kv_lora_rank"):  # latent attention, absorbed form: 1 shared cache [latent + rope], value = latent
        return H, 1, c["kv_lora_rank"] + c["qk_rope_head_dim"], c["kv_lora_rank"], (c["qk_nope_head_dim"] + c["qk_rope_head_dim"]) ** -0.5
    d = c.get("head_dim") or c["hidden_size"] // H
    scale = c.get("query_pre_attn_scalar", d) ** -0.5
    return H, c.get("num_key_value_heads", H), d, d, scale


def run(slug, n):
    H, KV, dk, dv, scale = shapes(slug)
    g = torch.Generator(device=dev).manual_seed(0)
    q = torch.randn(1, H, 1, dk, device=dev, dtype=torch.bfloat16, generator=g)
    k = torch.randn(1, KV, n, dk, device=dev, dtype=torch.bfloat16, generator=g)
    v = (k[..., :dv] if dv < dk else torch.randn(1, KV, n, dv, device=dev, dtype=torch.bfloat16, generator=g))
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=scale, enable_gqa=True)
    out = {}
    for name, be in (("flash", SDPBackend.FLASH_ATTENTION), ("efficient", SDPBackend.EFFICIENT_ATTENTION)):
        try:
            with sdpa_kernel([be]):
                fn = lambda: F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=True)
                o = fn()
                err = float((o.float() - ref).abs().max() / ref.abs().max())
                if err >= 2e-2:
                    out[name] = dict(error=f"wrong output: rel error {err:.3g}"); continue
                ts = [timeit(fn) for _ in range(2)]
            read = (k.numel() * 2 + (0 if dv < dk else v.numel() * 2))  # K read once; V too unless it is part of K
            out[name] = dict(us_runs=[round(t, 1) for t in ts], us=round(statistics.median(ts), 1), rel_error=err,
                             MB_read=round(read / 1e6, 2), GBps=round(read / (statistics.median(ts) * 1e-6) / 1e9),
                             flops=2 * H * n * (dk + dv))
        except Exception as e:
            out[name] = dict(error=f"{type(e).__name__}: {str(e)[:160]}")
    return dict(heads=H, kv_heads=KV, dk=dk, dv=dv, **out)


if __name__ == "__main__":
    res = {}
    for p in sorted(os.listdir(os.path.join(HERE, "packages_hub_speed"))):
        rp = os.path.join(HERE, "packages_hub_speed", p, "report.json")
        if not os.path.exists(rp):
            continue
        r = json.load(open(rp))
        res[p] = {}
        for n in sorted({int(x) for x in (r["steps"].get("speed") or {})} | {4096, 16384, 32768}):
            try:
                res[p][str(n)] = run(p, n)
            except torch.OutOfMemoryError as e:
                res[p][str(n)] = dict(error="out of memory")
            torch.cuda.empty_cache()
            print(p, n, {k: (v.get("us"), v.get("error")) for k, v in res[p][str(n)].items() if isinstance(v, dict)}, flush=True)
    json.dump(res, open(os.path.join(HERE, "baselines.json"), "w"), indent=1)
