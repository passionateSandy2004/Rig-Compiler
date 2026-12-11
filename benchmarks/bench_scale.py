"""[option f] Large-scale decode tests, ours vs vLLM's Triton decode kernel (third_party/vllm, v0.35.0), on this GPU.

TEST 2 (every model): batched decode, B sequences with mixed lengths (uniform random 1024..8192, fixed seed), caches
in vLLM's paged layout [pages, 16, kv_heads, width] with pages handed out in random order (a fragmented pool).
ONE cache buffer in memory is read by both kernels (ours through strides + the same block table), so the bytes
are identical by construction. Both outputs checked per sequence against an fp32 reference (bf16 threshold 2e-2).
Tile choice, both sides, by the same on-GPU sweep, fastest kept: num_kv_splits / SPLITS in {1,2,4,8,16,32,64} for both;
ours additionally x BLOCK_N in {autotuned, 32, 64} (HB / warps / stages from the autotuned package).

TEST 1 (DeepSeek-V2-Lite, MLA): vLLM's day-one path (before its MLA support) expanded the latent into per-head K
(nope 128 + rope 64 = 192) and V (128) and ran its ordinary attention kernel; here that is vLLM's own Triton
kernel in MHA mode on the expanded cache. Versus vLLM's MLA kernel (is_mla=True) and ours (compiled from the
model code). The expanded K/V are built from the latent with random up-projections, so all three compute the
same attention; checked against each other. Users per GPU: arithmetic from cache bytes per token.

Writes bench_scale.json."""
import json, math, os, statistics, sys
import torch
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root: configs_hub/, packages_hub_speed/, gpu_desc.json, results
os.makedirs(os.path.join(HERE, ".tmp"), exist_ok=True)
import vllm_compare as vc  # stubs + vendored vLLM kernel (vc.vk), timing helpers
vk = vc.vk
from bytesfirst import trace_frontend as tf
from bytesfirst.byte_compiler import compile_model
from bytesfirst.codegen import spec_from_plan, emit_triton_paged, launch_args_paged, TileConfig, _p2
import importlib.util

dev = "cuda"
PAGE = 16
BW = vc.BW
GB = 1e9


def load_paged(spec, name):
    path = os.path.join(HERE, ".tmp", f"pg_{name}.py")
    open(path, "w").write(emit_triton_paged(spec, f"pg_{name}"))
    sp = importlib.util.spec_from_file_location(f"pg_{name}", path)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return getattr(m, f"pg_{name}_partial"), getattr(m, f"pg_{name}_combine")


def model_spec(slug):
    cfg, meta = tf.load_config(os.path.join(HERE, "configs_hub", f"{slug}.json"))
    attn, rot, _ = tf.build_module(cfg, meta["layer"])
    ir = tf.build_ir(tf.trace_structure(attn, rot), slug)
    spec = spec_from_plan(ir.model, compile_model(ir.model, 32768)[0])
    rep = json.load(open(os.path.join(HERE, "packages_hub_speed", slug, "report.json")))
    return cfg, spec, rep


def timeit(fn, reps=20):
    return vc.timeit(fn, reps)


class Paged:
    """A fragmented page pool holding B sequences, vLLM layout; our per-part views share its memory."""
    def __init__(self, spec, lens, seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        self.spec, self.lens = spec, lens
        H, G = spec.heads, spec.groups
        widths = [w for _, w in spec.score_parts]
        self.mla = spec.value_reuses_part is not None
        self.order = ([spec.value_reuses_part] if self.mla else []) + [i for i in range(len(widths)) if i != spec.value_reuses_part]
        npages = [math.ceil(n / PAGE) for n in lens]
        total = sum(npages)
        perm = torch.randperm(total, device=dev, generator=g).to(torch.int32)
        self.bt = torch.zeros(len(lens), max(npages), dtype=torch.int32, device=dev)
        o = 0
        for b, k in enumerate(npages):
            self.bt[b, :k] = perm[o:o + k]; o += k
        Wk = sum(widths)
        self.kbuf = torch.randn(total, PAGE, G, Wk, device=dev, dtype=torch.bfloat16, generator=g)
        offs, c = {}, 0
        for i in self.order:
            offs[i] = c; c += widths[i]
        self.C = [self.kbuf[..., offs[i]:offs[i] + widths[i]] for i in range(len(widths))]
        if self.mla:
            self.vbuf = self.kbuf[..., :spec.value_width]
            self.CV = []
        else:
            self.vbuf = torch.randn(total, PAGE, G, spec.value_width, device=dev, dtype=torch.bfloat16, generator=g)
            self.CV = [self.vbuf]
        self.Q = [torch.randn(len(lens), H, w, device=dev, dtype=torch.bfloat16, generator=g) for w in widths]
        self.qv = torch.cat([self.Q[i] for i in self.order], -1).contiguous()
        self.seq = torch.tensor(lens, dtype=torch.int32, device=dev)

    def cache_bytes(self):
        per_tok = self.kbuf[0, 0].numel() + (0 if self.mla else self.vbuf[0, 0].numel())
        return sum(self.lens) * per_tok * 2

    def reference(self, b):
        sp = self.spec
        n = self.lens[b]
        tok = (self.bt[b, :math.ceil(n / PAGE)].long()[:, None] * PAGE + torch.arange(PAGE, device=dev)).reshape(-1)[:n]
        flat_k = self.kbuf.reshape(-1, sp.groups, self.kbuf.shape[-1])[tok].float()  # [n, G, Wk]
        flat_v = self.vbuf.reshape(-1, sp.groups, sp.value_width)[tok].float()
        hpg = sp.heads // sp.groups
        k = flat_k.permute(1, 0, 2).repeat_interleave(hpg, 0)
        v = flat_v.permute(1, 0, 2).repeat_interleave(hpg, 0)
        s = torch.einsum("hw,hnw->hn", self.qv[b].float(), k) * sp.scale
        if sp.softcap:
            s = sp.softcap * torch.tanh(s)  # our front end folds 1/cap into scale
        return torch.einsum("hn,hnd->hd", torch.softmax(s, -1), v)


def ours_fn(P, kern, tc):
    sp = P.spec
    part, comb = kern
    B, H = len(P.lens), sp.heads
    S, DV = tc.SPLITS, _p2(sp.value_width)
    MidO = torch.empty(B * H, S, DV, device=dev); MidM = torch.empty(B * H, S, device=dev); MidL = torch.empty(B * H, S, device=dev)
    Out = torch.empty(B * H, DV, device=dev)
    Sink = (torch.full((H,), -1e30, device=dev),) if sp.sinks else ()
    grid, consts, opts = launch_args_paged(sp, tc, B, PAGE)
    bufs = P.C + P.CV
    strides = [x for c in bufs for x in (c.stride(0), c.stride(1), c.stride(2))]
    def f():
        part[grid](*P.Q, *bufs, P.bt, P.seq, MidO, MidM, MidL, P.bt.stride(0), sp.heads_per_group, *strides,
                   float(sp.scale), **consts, **opts)
        comb[(B * H,)](MidO, MidM, MidL, Out, *Sink, DV=DV, SPLITS=S, NH=H)
    return f, (lambda: Out.view(B, H, DV)[..., :sp.value_width])


def vllm_fn(P, splits, cap):
    sp = P.spec
    B, H = len(P.lens), sp.heads
    o = torch.empty(B, H, sp.value_width, device=dev, dtype=torch.bfloat16); lse = torch.empty(B, H, device=dev)
    logits = torch.empty(B, H, splits, sp.value_width + 1, device=dev)
    v_scale = sp.scale * cap if cap else sp.scale  # vLLM: cap * tanh(sm_scale * q.k / cap)
    def f():
        vk.decode_attention_fwd(P.qv, P.kbuf, P.vbuf, o, lse, P.bt, P.seq, logits, splits, v_scale, PAGE, cap or 0.0, is_mla=P.mla)
    return f, (lambda: o)


def max_err(P, get, refs):
    out = get().float()
    return max(float((out[b] - refs[b]).abs().max() / refs[b].abs().max()) for b in range(len(P.lens)))


def best_ours(P, kern_cache, slug, rep):
    t0 = rep["steps"]["speed"].get("4096", rep["steps"]["speed"]["32768"])["tiles"]
    base = {k: t0.get(k, 0) for k in TileConfig.__dataclass_fields__}
    best = None
    for bn in sorted({base["BLOCK_N"], 32, 64}):
        for S in (1, 2, 4, 8, 16, 32, 64):
            tc = TileConfig(**dict(base, BLOCK_N=bn, SPLITS=S))
            try:
                f, get = ours_fn(P, kern_cache, tc)
                f(); torch.cuda.synchronize()
                t = timeit(f)
            except Exception as e:  # resource limits for some tiles
                continue
            if best is None or t < best[0]:
                best = (t, tc, f, get)
    return best


def best_vllm(P, cap):
    best = None
    for splits in (1, 2, 4, 8, 16, 32, 64):
        f, get = vllm_fn(P, splits, cap)
        f(); torch.cuda.synchronize()
        t = timeit(f)
        if best is None or t < best[0]:
            best = (t, splits, f, get)
    return best


def measure(P, ob, vb, refs):
    """Accuracy, then 2 interleaved runs each (after warm-up)."""
    eo = max_err(P, ob[3], refs) if refs else None
    ev = max_err(P, vb[3], refs) if refs else None
    vc.warm_gpu()
    to, tv = [], []
    for _ in range(2):
        to.append(timeit(ob[2])); tv.append(timeit(vb[2]))
    return eo, ev, to, tv


def test2(slugs, batches=(1, 4, 16, 64)):
    rng = torch.Generator().manual_seed(7)
    all_lens = torch.randint(1024, 8193, (max(batches),), generator=rng).tolist()
    out = {}
    for slug in slugs:
        cfg, spec, rep = model_spec(slug)
        kern = load_paged(spec, slug)
        cap = spec.softcap or 0.0
        hpg = spec.heads_per_group
        res = dict(heads=spec.heads, kv_heads=spec.groups, softcap=cap, sinks_in_model=spec.sinks, latent=spec.value_reuses_part is not None, batch={})
        for B in batches:
            lens = all_lens[:B]
            try:
                P = Paged(spec, lens, seed=B)
                refs = [P.reference(b) for b in range(B)]
                ob = best_ours(P, kern, slug, rep)
                vb = best_vllm(P, cap)
                eo, ev, to, tv = measure(P, ob, vb, refs)
            except torch.OutOfMemoryError as e:
                res["batch"][str(B)] = dict(error="CUDA out of memory (4 GB card)")
                print(slug, B, "OOM", flush=True)
                torch.cuda.empty_cache(); break
            cb = P.cache_bytes()
            hb = math.ceil(hpg / ob[1].HB)
            bytes_o = cb * hb
            bytes_v = cb * (math.ceil(hpg / 16) if hpg > 1 else 1)
            mo, mv = statistics.median(to), statistics.median(tv)
            res["batch"][str(B)] = dict(
                tokens_in_cache=sum(lens), cache_MB=round(cb / 1e6, 1),
                ours_us=round(mo, 1), ours_runs=[round(x, 1) for x in to], vllm_us=round(mv, 1), vllm_runs=[round(x, 1) for x in tv],
                ratio=round(mv / mo, 2), ours_tok_s=round(B / (mo * 1e-6)), vllm_tok_s=round(B / (mv * 1e-6)),
                ours_pct_bw=round(100 * bytes_o / (mo * 1e-6) / GB / BW), vllm_pct_bw=round(100 * bytes_v / (mv * 1e-6) / GB / BW),
                ours_MB_read=round(bytes_o / 1e6, 1), vllm_MB_read=round(bytes_v / 1e6, 1),
                ours_tile=dict(HB=ob[1].HB, BLOCK_N=ob[1].BLOCK_N, SPLITS=ob[1].SPLITS), vllm_splits=vb[1],
                err_ours=eo, err_vllm=ev)
            r = res["batch"][str(B)]
            print(slug, "B", B, "ours", r["ours_us"], "vLLM", r["vllm_us"], "ratio", r["ratio"], "bw", r["ours_pct_bw"], r["vllm_pct_bw"],
                  f"err {eo:.1e} {ev:.1e}", flush=True)
            del P, refs, ob, vb; torch.cuda.empty_cache()
        out[slug] = res
    return out


def param_count(cfg):
    from transformers import AutoModelForCausalLM
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(cfg)
    return sum(p.numel() for p in m.parameters())


def test1():
    slug = "deepseek_v2_lite"
    cfg, spec, rep = model_spec(slug)
    H = cfg.num_attention_heads
    L = cfg.num_hidden_layers
    R, Dr, Dn, Dv = cfg.kv_lora_rank, cfg.qk_rope_head_dim, cfg.qk_nope_head_dim, cfg.v_head_dim
    params = param_count(cfg)
    per_tok_layer = {"vllm_day_one_expanded": H * (Dn + Dr + Dv) * 2, "latent (vLLM MLA and ours)": (R + Dr) * 2}
    # users per GPU: KV budget / (bytes per token, all layers x context)
    budgets = {"this RTX 3050 4 GB (cache only, weights cannot fit)": 3.0e9,
               "H100 80 GB (arithmetic): 80 GB - bf16 weights - 8 GB reserve": 80e9 - params * 2 - 8e9}
    users = {}
    for ctx in (4096, 32768):
        for bname, bud in budgets.items():
            for lname, bpt in per_tok_layer.items():
                users[f"{ctx}|{bname}|{lname}"] = int(bud // (bpt * L * ctx))
    # timing at ctx 4096, batch = users that fit on this card for each layout, plus equal batches
    ctx = 4096
    u_exp = users[f"{ctx}|this RTX 3050 4 GB (cache only, weights cannot fit)|vllm_day_one_expanded"]
    u_lat = users[f"{ctx}|this RTX 3050 4 GB (cache only, weights cannot fit)|latent (vLLM MLA and ours)"]
    kern = load_paged(spec, slug)
    rows = {}
    g = torch.Generator(device=dev).manual_seed(11)
    Wuk = torch.randn(H, Dn, R, device=dev, generator=g) / math.sqrt(R)
    Wuv = torch.randn(H, Dv, R, device=dev, generator=g) / math.sqrt(R)
    for B in sorted({1, u_exp, u_lat}):
        lens = [ctx] * B
        P = Paged(spec, lens, seed=100 + B)  # latent pool: [pages, 16, 1, 512 latent | 64 rope]
        # ours and vLLM-MLA on the latent cache
        ob = best_ours(P, kern, slug, rep)
        vb = best_vllm(P, 0.0)
        # day-one expansion of the SAME latent cache: K = [W_uk c | rope], V = W_uv c, per head (16 heads, MHA)
        lat = P.kbuf[..., :R].float()  # [pages, 16, 1, R]
        rope = P.kbuf[..., R:]
        try:
            Kn = torch.einsum("ptgr,hdr->pthd", lat, Wuk).to(torch.bfloat16)
            Kexp = torch.cat([Kn, rope.expand(-1, -1, H, -1)], -1).contiguous()  # [pages, 16, H, 192]
            Vexp = torch.einsum("ptgr,hdr->pthd", lat, Wuv).to(torch.bfloat16).contiguous()  # [pages, 16, H, 128]
        except torch.OutOfMemoryError:
            rows[str(B)] = dict(error="expanded cache does not fit"); del P; torch.cuda.empty_cache(); continue
        del lat
        # choose q_nope, then set the latent query to q_nope @ W_uk (weight absorption), in place
        q_nope = torch.randn(B, H, Dn, device=dev, generator=g)
        P.Q[spec.value_reuses_part].copy_(torch.einsum("bhd,hdr->bhr", q_nope, Wuk).to(torch.bfloat16))
        P.qv.copy_(torch.cat([P.Q[i] for i in P.order], -1))  # in place: the vLLM closure holds this tensor
        q_rope = P.Q[[i for i in P.order if i != spec.value_reuses_part][0]]
        qexp = torch.cat([q_nope.to(torch.bfloat16), q_rope], -1).contiguous()  # [B, H, 192]
        o_d = torch.empty(B, H, Dv, device=dev, dtype=torch.bfloat16); lse = torch.empty(B, H, device=dev)
        best_d = None
        for splits in (1, 2, 4, 8, 16, 32):
            logits = torch.empty(B, H, splits, Dv + 1, device=dev)
            f = (lambda lg=logits, s=splits: vk.decode_attention_fwd(qexp, Kexp, Vexp, o_d, lse, P.bt, P.seq, lg, s, spec.scale, PAGE, 0.0))
            f(); torch.cuda.synchronize()
            t = timeit(f)
            if best_d is None or t < best_d[0]:
                best_d = (t, splits, f)
        # re-pick ours/vLLM-MLA tiles after the query change (inputs changed, tiles not), run once for outputs
        ob[2](); vb[2](); best_d[2](); torch.cuda.synchronize()
        # compare in the expanded space: ours/vLLM-MLA give latent outputs -> apply W_uv per head
        def up(o_lat):
            return torch.einsum("bhr,hdr->bhd", o_lat.float(), Wuv)
        y_d = o_d.float()
        y_o = up(ob[3]()); y_v = up(vb[3]())
        nrm = y_d.abs().max()
        e_od = float((y_o - y_d).abs().max() / nrm); e_vd = float((y_v - y_d).abs().max() / nrm)
        vc.warm_gpu()
        td, to, tv = [], [], []
        for _ in range(2):
            td.append(timeit(best_d[2])); to.append(timeit(ob[2])); tv.append(timeit(vb[2]))
        md, mo, mv = statistics.median(td), statistics.median(to), statistics.median(tv)
        lat_bytes = P.cache_bytes()
        exp_bytes = sum(lens) * H * (Dn + Dr + Dv) * 2
        rows[str(B)] = dict(
            context=ctx, day_one_us=round(md, 1), day_one_runs=[round(x, 1) for x in td], day_one_splits=best_d[1],
            vllm_mla_us=round(mv, 1), vllm_mla_runs=[round(x, 1) for x in tv], vllm_mla_splits=vb[1],
            ours_us=round(mo, 1), ours_runs=[round(x, 1) for x in to], ours_tile=dict(HB=ob[1].HB, BLOCK_N=ob[1].BLOCK_N, SPLITS=ob[1].SPLITS),
            day_one_MB=round(exp_bytes / 1e6, 1), latent_MB=round(lat_bytes / 1e6, 1),
            day_one_pct_bw=round(100 * exp_bytes / (md * 1e-6) / GB / BW), vllm_mla_pct_bw=round(100 * lat_bytes / (mv * 1e-6) / GB / BW),
            ours_pct_bw=round(100 * lat_bytes / (mo * 1e-6) / GB / BW),
            err_ours_vs_day_one=e_od, err_vllm_mla_vs_day_one=e_vd,
            per_model_step_ms_arith=dict(day_one=round(md * L / 1000, 2), vllm_mla=round(mv * L / 1000, 2), ours=round(mo * L / 1000, 2)))
        print("T1 B", B, "day-one", round(md, 1), "vLLM-MLA", round(mv, 1), "ours", round(mo, 1), f"err {e_od:.1e} {e_vd:.1e}", flush=True)
        del P, Kexp, Vexp, ob, vb, best_d; torch.cuda.empty_cache()
    return dict(params=params, layers=L, bytes_per_token_per_layer=per_tok_layer, budgets_bytes=budgets, users=users, timing=rows)


if __name__ == "__main__":
    path = os.path.join(HERE, "bench_scale.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "test1"):
        res["test1"] = test1(); json.dump(res, open(path, "w"), indent=1)
    if which in ("all", "test2"):
        slugs = sys.argv[2:] or ["deepseek_v2_lite", "qwen2_5_0_5b", "qwen3_0_6b", "olmo2_1b", "gemma2_2b", "gpt_oss_20b"]
        t2 = res.get("test2", {})
        t2.update(test2(slugs)); res["test2"] = t2
        json.dump(res, open(path, "w"), indent=1)
