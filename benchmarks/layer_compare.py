"""[option f] Generated vs hand-written: one DeepSeek-V2-Lite MLA decode step (one layer, attention part),
step by step, three paths on the SAME latent cache (official config shapes, random weights, bf16):

  vLLM hand-written MLA (v0.35.0, CUDA/bf16 branch, reproduced op for op from the vendored sources):
    mla_attention.py _prepare_mqa_query:  ql = empty(B,N,L); torch.bmm(q_nope(N,B,P), W_UK_T(N,P,L), out=ql.transpose(0,1))
    mla_attention.py:1444                 q = torch.cat((ql, q_pe), -1)                                   (B,N,L+R)
    triton_mla.py forward_mqa:            o = zeros(B,N,L); lse = zeros(B,N); logits = empty(B,N,S,L+1)
                                          S = _compute_num_kv_splits(max_seq_len, SMs); decode_attention_fwd(..., is_mla=True)
    mla_attention.py _v_up_proj:          torch.bmm(o(N,B,L), W_UV(N,L,V), out=out.transpose(0,1))   (B,N,V)
  Ours (plan found by the compiler from the model code: score part 0 = q_nope @ W_kv_b_proj[k] @ latent,
    score part 1 = q_pe @ k_pe, value = latent, output = W_kv_b_proj[v] @ o_latent):
    query prep:   torch.bmm(q_nope, W_k, out=Q0) (same op as vLLM, no concat: parts are separate kernel inputs)
    kernel:       generated partial + combine (tile from the package's on-GPU autotune; batched: on-GPU sweep)
    output prep:  cast o_latent to bf16, torch.bmm(o, W_v)
  vLLM day-one (before MLA support): expanded per-head K = [W_UK c | k_pe] (192) and V = W_UV c (128) in the cache;
    q = cat(q_nope, q_pe); vLLM's ordinary Triton decode kernel (MHA, 16 heads) with its own split rule; no up-projection.

All three are checked against an fp32 reference before timing. Writes layer_compare.json."""
import json, math, os, statistics, sys
import torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root: configs_hub/, packages_hub_speed/, gpu_desc.json, results
os.makedirs(os.path.join(HERE, ".tmp"), exist_ok=True)
import vllm_compare as vc
import bench_scale as bs
from bytesfirst.codegen import TileConfig, _p2, launch_args_paged

vk = vc.vk
dev = "cuda"
PAGE = 16
SMS = torch.cuda.get_device_properties(0).multi_processor_count
BW = vc.BW


def vllm_splits(max_len):  # triton_mla.py _compute_num_kv_splits (copied rule)
    import triton
    return min(triton.next_power_of_2(max(1, max_len // 512)), SMS * 2)


def tmed(fn, reps):
    vc.warm_gpu(150)
    runs = [vc.timeit(fn, reps) for _ in range(2)]
    return statistics.median(runs), runs


def run_case(spec, rep, kern, cfg, lens, reps, seed):
    H, R, Dr, Dn, Dv = cfg.num_attention_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim, cfg.qk_nope_head_dim, cfg.v_head_dim
    B = len(lens)
    g = torch.Generator(device=dev).manual_seed(seed)
    P = bs.Paged(spec, lens, seed)  # latent pool [pages, 16, 1, 512 | 64]
    ri = spec.value_reuses_part
    pe_i = [i for i in P.order if i != ri][0]
    W_UK_T = (torch.randn(H, Dn, R, device=dev, generator=g) / math.sqrt(Dn)).to(torch.bfloat16)  # (N, P, L)
    W_UV = (torch.randn(H, R, Dv, device=dev, generator=g) / math.sqrt(R)).to(torch.bfloat16)  # (N, L, V)
    q_nope = torch.randn(B, H, Dn, device=dev, generator=g).to(torch.bfloat16)
    q_pe = torch.randn(B, H, Dr, device=dev, generator=g).to(torch.bfloat16).contiguous()

    # fp32 reference (expanded maths)
    refs = []
    for b in range(B):
        n = lens[b]
        tok = (P.bt[b, :math.ceil(n / PAGE)].long()[:, None] * PAGE + torch.arange(PAGE, device=dev)).reshape(-1)[:n]
        rows = P.kbuf.reshape(-1, P.kbuf.shape[-1])[tok].float()
        c, kpe = rows[:, :R], rows[:, R:]
        kn = torch.einsum("hpl,nl->hnp", W_UK_T.float(), c)
        s = (torch.einsum("hp,hnp->hn", q_nope[b].float(), kn) + q_pe[b].float() @ kpe.T) * spec.scale
        v = torch.einsum("hlv,nl->hnv", W_UV.float(), c)
        refs.append(torch.einsum("hn,hnv->hv", torch.softmax(s, -1), v))

    out = {}
    # ---------------- vLLM hand-written MLA
    Sv = vllm_splits(max(lens))
    qnT = q_nope.transpose(0, 1)
    ql = torch.empty(B, H, R, device=dev, dtype=torch.bfloat16)
    st = {}
    st["q_absorb"] = lambda: torch.bmm(qnT, W_UK_T, out=ql.transpose(0, 1))
    qcat = [None]
    st["q_concat"] = lambda: qcat.__setitem__(0, torch.cat((ql, q_pe), -1))
    o_v, lse = torch.zeros(B, H, R, device=dev, dtype=torch.bfloat16), torch.zeros(B, H, device=dev)
    logits = torch.empty(B, H, Sv, R + 1, device=dev)
    st["alloc_zero_o_lse"] = lambda: (o_v.zero_(), lse.zero_())
    kv_c = P.kbuf[..., :R]
    st["mla_kernel(2 launches)"] = lambda: vk.decode_attention_fwd(qcat[0], P.kbuf, kv_c, o_v, lse, P.bt, P.seq, logits, Sv, spec.scale, PAGE, 0.0, is_mla=True)
    y_v = torch.empty(B, H, Dv, device=dev, dtype=torch.bfloat16)
    oT = o_v.transpose(0, 1)
    st["v_up_proj"] = lambda: torch.bmm(oT, W_UV, out=y_v.transpose(0, 1))
    def whole_v():
        for f in st.values():
            f()
    whole_v(); torch.cuda.synchronize()
    out["vllm_mla"] = dict(steps=st, whole=whole_v, y=y_v, splits=Sv)

    # ---------------- ours
    if B == 1:
        t0 = rep["steps"]["speed"].get(str(lens[0]), rep["steps"]["speed"]["32768"])["tiles"]
        tc = TileConfig(**{k: t0.get(k, 0) for k in TileConfig.__dataclass_fields__})
        f_k, get_k = bs.ours_fn(P, kern, tc)
    else:
        best = bs.best_ours(P, kern, "deepseek_v2_lite", rep)
        tc, f_k, get_k = best[1], best[2], best[3]
    so = {}
    Q0 = P.Q[ri]
    so["q_absorb"] = lambda: torch.bmm(qnT, W_UK_T, out=Q0.transpose(0, 1))
    P.Q[pe_i].copy_(q_pe)  # the rope query is passed as is (separate kernel input, no concat)
    so["kernel(partial+combine)"] = f_k
    ob = torch.empty(B, H, R, device=dev, dtype=torch.bfloat16)
    so["cast_o_bf16"] = lambda: ob.copy_(get_k())
    y_o = torch.empty(B, H, Dv, device=dev, dtype=torch.bfloat16)
    obT = ob.transpose(0, 1)
    so["v_up_proj"] = lambda: torch.bmm(obT, W_UV, out=y_o.transpose(0, 1))
    def whole_o():
        for f in so.values():
            f()
    whole_o(); torch.cuda.synchronize()
    out["ours"] = dict(steps=so, whole=whole_o, y=y_o, tile=dict(HB=tc.HB, BLOCK_N=tc.BLOCK_N, SPLITS=tc.SPLITS, num_warps=tc.num_warps, num_stages=tc.num_stages))

    # ---------------- vLLM day-one (expanded cache)
    try:
        lat = P.kbuf[..., :R]
        Kn = torch.einsum("ptgl,hdl->pthd", lat.float(), W_UK_T.float()).to(torch.bfloat16)  # W_UK_T is (N, P, L)
        Kexp = torch.cat([Kn, P.kbuf[..., R:].expand(-1, -1, H, -1)], -1).contiguous()  # [pages, 16, H, 192]
        del Kn
        Vexp = torch.einsum("ptgl,hlv->pthv", lat.float(), W_UV.float()).to(torch.bfloat16).contiguous()
        Sd = vllm_splits(max(lens))
        sd = {}
        qd = [None]
        sd["q_concat"] = lambda: qd.__setitem__(0, torch.cat((q_nope, q_pe), -1))
        o_d, lse_d = torch.zeros(B, H, Dv, device=dev, dtype=torch.bfloat16), torch.zeros(B, H, device=dev)
        lg_d = torch.empty(B, H, Sd, Dv + 1, device=dev)
        sd["alloc_zero_o_lse"] = lambda: (o_d.zero_(), lse_d.zero_())
        sd["mha_kernel(2 launches)"] = lambda: vk.decode_attention_fwd(qd[0], Kexp, Vexp, o_d, lse_d, P.bt, P.seq, lg_d, Sd, spec.scale, PAGE, 0.0)
        def whole_d():
            for f in sd.values():
                f()
        whole_d(); torch.cuda.synchronize()
        out["day_one"] = dict(steps=sd, whole=whole_d, y=o_d, splits=Sd, mem=(Kexp, Vexp))
    except torch.OutOfMemoryError:
        out["day_one"] = None
        torch.cuda.empty_cache()

    # accuracy
    res = {}
    for k, d in out.items():
        if d is None:
            res[k] = dict(error="expanded cache does not fit in 4 GB")
            continue
        err = max(float((d["y"][b].float() - refs[b]).abs().max() / refs[b].abs().max()) for b in range(B))
        res[k] = dict(err=err)
    # timing: steps and whole layer
    for k, d in out.items():
        if d is None:
            continue
        r = res[k]
        r["steps_us"] = {}
        for name, f in d["steps"].items():
            m, runs = tmed(f, reps)
            r["steps_us"][name] = dict(median=round(m, 1), runs=[round(x, 1) for x in runs])
        m, runs = tmed(d["whole"], reps)
        r["layer_us"] = dict(median=round(m, 1), runs=[round(x, 1) for x in runs])
        for extra in ("splits", "tile"):
            if extra in d:
                r[extra] = d[extra]
    tokens = sum(lens)
    res["bytes"] = dict(latent_cache_MB=round(tokens * (R + Dr) * 2 / 1e6, 2), expanded_cache_MB=round(tokens * H * (Dn + Dr + Dv) * 2 / 1e6, 2),
                        W_UK_MB=round(W_UK_T.numel() * 2 / 1e6, 2), W_UV_MB=round(W_UV.numel() * 2 / 1e6, 2))
    for k in ("vllm_mla", "ours", "day_one"):
        if "layer_us" in res.get(k, {}):
            cache = res["bytes"]["expanded_cache_MB" if k == "day_one" else "latent_cache_MB"] * 1e6
            kern_key = [s for s in res[k]["steps_us"] if "kernel" in s][0]
            res[k]["kernel_pct_bw"] = round(100 * cache / (res[k]["steps_us"][kern_key]["median"] * 1e-6) / 1e9 / BW)
    print(B, lens[:3], {k: (v.get("layer_us", {}).get("median"), v.get("err")) for k, v in res.items() if k != "bytes"}, flush=True)
    del out, P
    torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    cfg, spec, rep = bs.model_spec("deepseek_v2_lite")
    kern = bs.load_paged(spec, "deepseek_v2_lite")
    results = dict(sm_count=SMS, cases={})
    for n in (4096, 16384, 32768):
        results["cases"][f"B1_{n}"] = run_case(spec, rep, kern, cfg, [n], 50, seed=n)
    rng = torch.Generator().manual_seed(7)
    lens_all = torch.randint(1024, 8193, (64,), generator=rng).tolist()
    for B in (4, 16, 64):
        results["cases"][f"B{B}_mixed"] = run_case(spec, rep, kern, cfg, lens_all[:B], 10, seed=1000 + B)
    json.dump(results, open(os.path.join(HERE, "layer_compare.json"), "w"), indent=1)
