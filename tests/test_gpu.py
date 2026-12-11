"""GPU (skipped without CUDA): the generated kernel on the device, and the batched paged form against a reference."""
import math, os, tempfile, importlib.util
import numpy as np
import pytest
torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.device_count() > 0), reason="needs a CUDA GPU")


def _load(src, name):
    p = os.path.join(tempfile.mkdtemp(), f"{name}.py")
    open(p, "w").write(src)
    sp = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return getattr(m, f"{name}_partial"), getattr(m, f"{name}_combine")


@pytest.mark.parametrize("kind", ["gqa", "mla"])
def test_kernel_on_gpu(kind):
    from _tiny import compile_tiny, rel_err
    from bytesfirst.codegen import emit_triton, run_compiled, TileConfig
    tf, ir, attn, rot, plan, spec = compile_tiny(kind)
    kern = _load(emit_triton(spec, f"g_{kind}"), f"g_{kind}")
    n = 300
    env = tf.AutoEnv(ir, attn, rot, n + 1)
    tc = TileConfig(HB=16, BLOCK_N=32, SPLITS=4, est_us=0, hbm_bytes=0, smem_bytes=0, reg_bytes=0, num_warps=4, num_stages=2)
    mk = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).cuda()
    got = run_compiled(ir.model, plan, spec, tc, env, kern, n + 1, make=mk, get=lambda t: t.cpu().numpy())
    assert rel_err(got, np.stack(env.ref)) < 5e-3


def test_paged_batched_kernel():
    """Batched decode over a fragmented page pool (block 16), sequences of different lengths, bf16."""
    from _tiny import compile_tiny
    from bytesfirst.codegen import emit_triton_paged, launch_args_paged, TileConfig, _p2
    _, _, _, _, _, spec = compile_tiny("gqa")
    part, comb = _load(emit_triton_paged(spec, "pg"), "pg")
    dev, PAGE, lens = "cuda", 16, [37, 300, 129]
    H, G, W, DVw = spec.heads, spec.groups, spec.score_parts[0][1], spec.value_width
    g = torch.Generator(device=dev).manual_seed(0)
    npg = [math.ceil(n / PAGE) for n in lens]
    perm = torch.randperm(sum(npg), device=dev, generator=g).to(torch.int32)
    bt = torch.zeros(len(lens), max(npg), dtype=torch.int32, device=dev)
    o = 0
    for b, k in enumerate(npg):
        bt[b, :k] = perm[o:o + k]; o += k
    K = torch.randn(sum(npg), PAGE, G, W, device=dev, dtype=torch.bfloat16, generator=g)
    V = torch.randn(sum(npg), PAGE, G, DVw, device=dev, dtype=torch.bfloat16, generator=g)
    Q = torch.randn(len(lens), H, W, device=dev, dtype=torch.bfloat16, generator=g)
    seq = torch.tensor(lens, dtype=torch.int32, device=dev)
    tc = TileConfig(HB=16, BLOCK_N=32, SPLITS=4, est_us=0, hbm_bytes=0, smem_bytes=0, reg_bytes=0, num_warps=4, num_stages=2)
    B, S, DV = len(lens), tc.SPLITS, _p2(DVw)
    MidO, MidM, MidL = torch.empty(B * H, S, DV, device=dev), torch.empty(B * H, S, device=dev), torch.empty(B * H, S, device=dev)
    Out = torch.empty(B * H, DV, device=dev)
    grid, consts, opts = launch_args_paged(spec, tc, B, PAGE)
    st = [x for c in (K, V) for x in (c.stride(0), c.stride(1), c.stride(2))]
    part[grid](Q, K, V, bt, seq, MidO, MidM, MidL, bt.stride(0), spec.heads_per_group, *st, float(spec.scale), **consts, **opts)
    comb[(B * H,)](MidO, MidM, MidL, Out, DV=DV, SPLITS=S, NH=H)
    out = Out.view(B, H, DV)[..., :DVw]
    hpg = H // G
    for b, n in enumerate(lens):
        tok = (bt[b, :npg[b]].long()[:, None] * PAGE + torch.arange(PAGE, device=dev)).reshape(-1)[:n]
        k = K.reshape(-1, G, W)[tok].float().permute(1, 0, 2).repeat_interleave(hpg, 0)
        v = V.reshape(-1, G, DVw)[tok].float().permute(1, 0, 2).repeat_interleave(hpg, 0)
        ref = torch.einsum("hn,hnd->hd", torch.softmax(torch.einsum("hw,hnw->hn", Q[b].float(), k) * spec.scale, -1), v)
        assert float((out[b] - ref).abs().max() / ref.abs().max()) < 2e-2  # bf16 threshold
