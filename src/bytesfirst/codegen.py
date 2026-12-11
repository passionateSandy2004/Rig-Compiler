"""GPU backend for the bytes-first compiler: plan -> kernel spec -> tile search -> Triton source.

Nothing here knows "MLA" or "GQA". The kernel spec is read off the compiler's plan:
  * each score term must be (token-independent prefix) @ (cached per-token tensor); the prefix is
    computed once per step ("query prep"), the cached tensor is what the kernel streams;
  * heads that read the same cached tensors form a group: one tile load serves the whole group;
  * if the value path reads a cached tensor the score already loaded, the tile is reused;
  * the token-independent factors in front of the value sum run after the kernel ("output prep").
Tile sizes come from a search scored by a GPU description (numbers only), then Triton source is
emitted for that spec.

[option b] Each cached tensor now has its own sharing (how many consecutive heads read the same slice),
read off the plan's cache names. When every cache has the same sharing the kernel shape is unchanged
("uniform"). When they differ ("mixed"), a program handles HB heads: caches shared by all of them are
loaded once per program and used with tensor-core dots; per-head caches are loaded per head and reduced
with multiply-and-sum. Every cache is laid out once per distinct slice.
The tile search now models what Triton allocates (query tiles, num_stages pipelined cache tiles, value
tile, layout-conversion scratch, the input element size, registers per thread), searches num_warps and
num_stages, and uses the measured compute rate for the input dtype.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np

from .byte_compiler import Model, Plan, eval_tree


# ------------------------------------------------------------------ GPU descriptions (numbers, not code)
GPUS = {
    "H100-SXM": dict(sms=132, smem_per_sm=228 * 1024, regs_per_sm=65536 * 4, hbm_bw=3.35e12 * 0.81,
                     tc_flops=989e12 * 0.43, min_dot=16, vendor="nvidia"),
    "MI300X": dict(sms=304, smem_per_sm=64 * 1024, regs_per_sm=131072 * 4, hbm_bw=5.3e12 * 0.81,
                   tc_flops=1307e12 * 0.43, min_dot=16, vendor="amd"),
    "B200": dict(sms=148, smem_per_sm=228 * 1024, regs_per_sm=65536 * 4, hbm_bw=8.0e12 * 0.81,
                 tc_flops=2250e12 * 0.43, min_dot=16, vendor="nvidia"),
}


@dataclass
class KernelSpec:
    model: str
    heads: int
    groups: int  # head groups that share the same cached tensors (uniform shape)
    heads_per_group: int
    score_parts: list  # [(cache_name, width)] one per score term
    value_cache: str
    value_width: int
    value_reuses_part: int | None  # index into score_parts when the value tile is already loaded
    scale: float
    notes: list = field(default_factory=list)
    part_share: list = field(default_factory=list)  # heads per distinct slice, per score part
    value_share: int = 0  # heads per distinct slice of the value cache
    shape: str = "uniform"  # "uniform": every cache shares alike; "mixed": per-part sharing
    softcap: float | None = None  # [option d] scores = softcap * tanh(scores) after sm_scale
    sinks: bool = False  # [option d] per-head extra logit (log-sum-exp) joins the softmax denominator, no value


class Unsupported(Exception):
    pass


def _cache_base(name: str) -> str:
    return name.split(":")[1].split(".")[0]


def _share(names: list, what: str) -> int:
    """Heads per distinct slice, given the cache name each head reads (slices must be contiguous)."""
    order = []
    for x in names:
        if x not in order:
            order.append(x)
    H = len(names)
    share = H // len(order)
    if share * len(order) != H or any(names[h] != order[h // share] for h in range(H)):
        raise Unsupported(f"{what}: heads reading the same slice are not contiguous")
    return share


def spec_from_plan(model: Model, plan: Plan) -> KernelSpec:
    return _with_score_ops(model, _spec_from_plan(model, plan))


def _spec_from_plan(model: Model, plan: Plan) -> KernelSpec:
    per_head = []
    for h in range(model.heads):
        parts = []
        for f, t in plan.score_chains[h]:
            pt = [x for x in f if x.per_token]
            if len(pt) != 1 or not f[-1].per_token or not f[-1].name.startswith("cache:"):
                raise Unsupported(f"score term of head {h} has a token-dependent factor inside the chain "
                                  f"({', '.join(x.name for x in pt)}); this kernel shape cannot stream it")
            if not (isinstance(t, tuple) and t[1] == len(f) - 1):
                raise Unsupported(f"score term of head {h} is not ordered as (prefix) @ cache; nothing to stream")
            parts.append(f[-1].name)
        lead, rest, _, _ = plan.out_chains[h]
        if len(rest) != 1:
            raise Unsupported("value path still multiplies per-token tensors by weights")
        per_head.append((tuple(parts), rest[0].name))
    H = model.heads
    P = len(per_head[0][0])
    part_share = [_share([per_head[h][0][i] for h in range(H)], f"score part {i}") for i in range(P)]
    value_share = _share([per_head[h][1] for h in range(H)], "value cache")
    parts0, v0 = per_head[0]
    widths = {}
    for f, t in plan.score_chains[0]:
        widths[f[-1].name] = f[-1].rows
    vrows = plan.out_chains[0][1][0].rows
    sp = [(_cache_base(n), widths[n]) for n in parts0]
    reuse = next((i for i, n in enumerate(parts0) if n == v0), None)
    if len(set(part_share + [value_share])) == 1:
        # uniform: every cache is shared by the same contiguous group of heads (original kernel shape)
        hpg = part_share[0]
        groups = H // hpg
        notes = [f"{groups} head group(s) of {hpg}: one cache tile load serves every head in a group"]
        if reuse is not None:
            notes.append(f"value tile is the score tile '{sp[reuse][0]}' already in registers: loaded once, used twice")
        return KernelSpec(model.name, H, groups, hpg, sp, _cache_base(v0), vrows, reuse, model.scale, notes,
                          part_share, value_share, "uniform")
    if value_share == 1:
        raise Unsupported("mixed sharing with a per-head value cache: kernel shape not emitted yet")
    if any(s != 1 and s % min(x for x in part_share + [value_share] if x > 1) for s in part_share + [value_share]):
        raise Unsupported("shared caches with sharing factors that do not nest")
    notes = ["mixed sharing: " + ", ".join(f"score '{b}' read by {s} head(s) per slice" for (b, _), s in zip(sp, part_share))
             + f", value '{_cache_base(v0)}' read by {value_share} head(s) per slice",
             "shared caches are loaded once per program of HB heads (tensor-core dot); per-head caches are "
             "loaded per head and reduced with multiply-and-sum (memory-bound, no tensor cores)"]
    if reuse is not None:
        notes.append(f"value tile is the score tile '{sp[reuse][0]}' already loaded: loaded once, used twice")
    return KernelSpec(model.name, H, 1, H, sp, _cache_base(v0), vrows, reuse, model.scale, notes,
                      part_share, value_share, "mixed")


# ------------------------------------------------------------------ tile search
@dataclass
class TileConfig:
    HB: int  # heads per program (padded to the matrix-unit minimum)
    BLOCK_N: int  # tokens per tile
    SPLITS: int  # programs along the context (split-K)
    est_us: float
    hbm_bytes: float
    smem_bytes: int  # predicted shared memory (bytes per program)
    reg_bytes: int  # predicted registers (bytes per program)
    num_warps: int = 4
    num_stages: int = 3
    BLOCK_D: int = 0  # width chunk for per-head score caches (mixed shape only)
    HBR: int = 0  # real heads per program (mixed shape only)
    regs_per_thread: int = 0  # predicted



def _with_score_ops(model, spec):
    """[option d] soft-capping and sink logits, read from the model (front end) — none for hand-written models."""
    spec.softcap = getattr(model, "softcap", None)
    spec.sinks = getattr(model, "sink_lse", None) is not None
    if spec.softcap:
        spec.notes.append(f"scores soft-capped: {spec.softcap:g} * tanh(s)")
    if spec.sinks:
        spec.notes.append("per-head sink logits join the softmax denominator (combine step)")
    return spec

def _p2(x):
    return 1 << (int(x) - 1).bit_length()


def _tc_flops(gpu, elem):
    """Measured tensor-core rate for the input dtype (falls back to the generic number)."""
    return gpu.get("tc_flops_bf16" if elem == 2 else "tc_flops_fp32", gpu["tc_flops"])


def predict_resources(spec: KernelSpec, HB, BLOCK_N, num_stages, num_warps, BLOCK_D, elem):
    """Shared memory (bytes) and registers (per thread) the generated kernel will need.
    Shared memory, as Triton allocates it for these kernels (checked against compiled kernels, see RUN_NOTES):
      * query tiles of the tensor-core score parts, staged once as dot operands: HB x sum(D) x elem
      * the probabilities p converted to the value dtype for the second dot: HB x BLOCK_N x elem
      * streamed tiles. With num_stages >= 2 Triton's software pipeline keeps (num_stages - 1) copies of every
        tile loaded in the loop: tensor-core score tiles BLOCK_N x D, the value tile BLOCK_N x DV when it is
        not a score tile, and (mixed shape) the per-head chunks HB x BLOCK_N x width, which the pipeliner also
        stages. With num_stages = 1 nothing is multi-buffered; the dot operands are staged once.
      * a value tile that reuses a score tile is needed in a second operand layout (one more tile) unless
        it is pipelined with 16-bit inputs.
      * (mixed shape) the value operand / accumulator conversion needs at least a [16, DV] fp32 block.
    Registers per thread: fp32 accumulator [HB, DV] + scores and probabilities [HB, BLOCK_N] (x2)
      + per-head chunks [HB, BLOCK_N, BLOCK_D] (loaded + fp32 copy) + the query tiles kept in registers as dot
      operands (HB x sum(D) x elem / 4 bytes per register), spread over 32 x num_warps threads,
      + a fixed 40 for addresses, masks and loop state. Above 255 the kernel spills, so such tiles rank last.
    """
    DV = _p2(spec.value_width)
    if spec.shape == "uniform":
        tc_parts = list(range(len(spec.score_parts)))
        ph_parts = []
    else:
        tc_parts = [i for i, s in enumerate(spec.part_share) if s > 1]
        ph_parts = [i for i, s in enumerate(spec.part_share) if s == 1]
    dq = sum(_p2(spec.score_parts[i][1]) for i in tc_parts)
    q = HB * dq * elem
    p = HB * BLOCK_N * elem
    t_tc = BLOCK_N * dq * elem
    t_v = 0 if spec.value_reuses_part is not None else BLOCK_N * DV * elem
    t_ph = sum(HB * BLOCK_N * math.ceil(spec.score_parts[i][1] / BLOCK_D) * BLOCK_D * elem for i in ph_parts)
    # a reused tile needs a second operand-layout copy when it is not pipelined (num_stages = 1) and, for fp32
    # inputs (TF32 operands), also when it is; with 16-bit inputs the pipelined buffer serves both dots.
    reused = spec.value_reuses_part is not None and not (num_stages > 1 and elem == 2)
    t_reuse = BLOCK_N * _p2(spec.score_parts[spec.value_reuses_part][1]) * elem if reused else 0
    if elem == 4:
        # fp32 (TF32) operand conversion of the reused tile: done in registers with 1 warp, about half a tile of
        # shared memory with 2 warps, a full tile from 4 warps (measured on the compiled kernels, rounded up)
        t_reuse = int(t_reuse * min(1.0, (num_warps - 1) / 2))
    if spec.shape == "uniform":
        stream = (t_tc + t_v) * max(1, num_stages - 1)
    else:
        stream = (t_tc + t_v + t_ph) * (num_stages - 1) if num_stages > 1 else t_tc + max(t_v, 16 * DV * 4)
    smem = q + p + stream + t_reuse
    threads = 32 * num_warps
    live = HB * DV + 2 * HB * BLOCK_N + sum(2 * HB * BLOCK_N * BLOCK_D for _ in ph_parts) + HB * dq * elem / 4
    regs = math.ceil(live / threads) + 40
    return int(smem), int(regs)


def search_tiles(spec: KernelSpec, gpu: dict, n: int, elem: int = 2, limit: int | None = 5,
                 check_fit: bool = True) -> tuple[TileConfig, list]:
    # [local change] `limit` added (default 5 = original behaviour); limit=None returns every candidate in
    # predicted order, so a candidate that does not fit this GPU's shared memory can be passed over.
    # [option b] candidates now include num_warps, num_stages and (mixed shape) BLOCK_D; a candidate is kept only
    # if its predicted shared memory fits gpu["smem_per_sm"]; candidates predicted to need > 255 registers per thread
    # (they would spill) rank after every non-spilling one.
    H = spec.heads
    DV = _p2(spec.value_width)
    tc = _tc_flops(gpu, elem)
    fma = gpu.get("fma_flops", tc / 8)
    lat = gpu.get("mem_latency_s", 600e-9)
    regs_total = gpu["regs_per_sm"] // 4
    cands = []
    if spec.shape == "uniform":
        hb_opts = sorted({max(gpu["min_dot"], 2 ** k) for k in range(0, 8) if 2 ** k <= max(spec.heads_per_group, 1) * 2})
        d_opts = [0]
    else:
        hb_opts = [2 ** k for k in range(0, 8) if gpu["min_dot"] <= 2 ** k <= max(H, gpu["min_dot"])]
        ph_w = [w for (_, w), s in zip(spec.score_parts, spec.part_share) if s == 1]
        d_opts = [d for d in (16, 32, 64) if d <= _p2(max(ph_w))]
    shared_min = min([s for s in spec.part_share + [spec.value_share] if s > 1] or [H])
    for HB in hb_opts:
        if spec.shape == "uniform":
            hb_real = min(HB, spec.heads_per_group)
            head_blocks = spec.groups * math.ceil(spec.heads_per_group / hb_real)
        else:
            hb_real = min(HB, shared_min)
            head_blocks = math.ceil(H / hb_real)
        for BLOCK_N in (16, 32, 64, 128):
            for BLOCK_D in d_opts:
                for num_stages in (3, 2, 1):
                    for num_warps in (4, 8, 2, 1):
                        smem, regs = predict_resources(spec, HB, BLOCK_N, num_stages, num_warps, BLOCK_D, elem)
                        # shared memory over the limit cannot launch (hard); registers over 255 only spill (soft)
                        if check_fit and smem > gpu["smem_per_sm"]:
                            continue
                        threads = 32 * num_warps
                        resident = max(1, min(gpu["smem_per_sm"] // max(smem, 1), regs_total // (min(regs, 255) * threads),
                                              48 // num_warps))
                        # bytes one program streams per iteration (tensor-core tiles + per-head chunks)
                        if spec.shape == "uniform":
                            step = BLOCK_N * elem * (sum(w for _, w in spec.score_parts) +
                                                     (0 if spec.value_reuses_part is not None else spec.value_width))
                        else:
                            step = BLOCK_N * elem * (sum(w for (_, w), s in zip(spec.score_parts, spec.part_share) if s > 1) +
                                                     hb_real * sum(w for (_, w), s in zip(spec.score_parts, spec.part_share) if s == 1) +
                                                     (0 if spec.value_reuses_part is not None else spec.value_width))
                        for SPLITS in (1, 2, 4, 8, 16, 32, 64):
                            programs = head_blocks * SPLITS
                            if SPLITS * BLOCK_N > n and SPLITS > 1:
                                continue
                            waves = math.ceil(programs / gpu["sms"])
                            occupancy = programs / (waves * gpu["sms"])
                            # latency hiding: bytes in flight per SM vs bandwidth x latency (Little's law)
                            inflight = min(resident, math.ceil(programs / gpu["sms"])) * max(1, num_stages - 1) * step
                            eff = min(1.0, inflight / (gpu["hbm_bw"] / gpu["sms"] * lat))
                            if spec.shape == "uniform":
                                bytes_ = head_blocks * n * (sum(w for _, w in spec.score_parts) +
                                                            (0 if spec.value_reuses_part is not None else spec.value_width)) * elem
                                tc_fl = 2 * H * n * (sum(w for _, w in spec.score_parts) + spec.value_width)
                                fma_fl = 0
                            else:
                                bytes_ = n * elem * (sum(w * (H if s == 1 else head_blocks) for (_, w), s in zip(spec.score_parts, spec.part_share)) +
                                                     (0 if spec.value_reuses_part is not None else spec.value_width * head_blocks))
                                tc_fl = 2 * H * n * (sum(w for (_, w), s in zip(spec.score_parts, spec.part_share) if s > 1) + spec.value_width)
                                fma_fl = 2 * H * n * sum(w for (_, w), s in zip(spec.score_parts, spec.part_share) if s == 1)
                            bytes_ += H * SPLITS * (spec.value_width + 2) * 4 * 2
                            pad = HB / hb_real  # wasted matrix-unit rows when fewer real heads than HB
                            # [option c] occupancy: warps resident per SM hide memory and issue latency; below
                            # gpu["occ_warps_mem"] / ["occ_warps_tc"] warps the memory / compute rate falls in proportion.
                            # Each wave of programs also pays a fixed start cost (q load, pipeline fill, combine)
                            # gpu["wave_s"]. All three are measured per GPU (occupancy_fit.py); absent = phase-b model.
                            act_warps = min(resident, math.ceil(programs / gpu["sms"])) * num_warps
                            occ_m = min(1.0, act_warps / gpu["occ_warps_mem"]) if gpu.get("occ_warps_mem") else 1.0
                            occ_c = min(1.0, act_warps / gpu["occ_warps_tc"]) if gpu.get("occ_warps_tc") else 1.0
                            t = max(bytes_ / (gpu["hbm_bw"] * occupancy * eff * occ_m), tc_fl * pad / (tc * occ_c),
                                    fma_fl / (fma * occ_c)) + 2e-6 * (SPLITS > 1) + \
                                math.ceil(math.ceil(programs / gpu["sms"]) / resident) * gpu.get("wave_s", 0.0)
                            cands.append(TileConfig(HB, BLOCK_N, SPLITS, t * 1e6, bytes_, smem, regs * threads * 4,
                                                    num_warps, num_stages, BLOCK_D, hb_real if spec.shape != "uniform" else 0, regs))
    # non-spilling tiles first (a spilling one is chosen only when nothing else fits); ties: prefer deeper
    # pipelining, Triton's default 4 warps, larger tiles
    cands.sort(key=lambda c: (c.regs_per_thread > 255, round(c.est_us, 3), -c.num_stages, abs(c.num_warps - 4), -c.BLOCK_N, -c.HB))
    if not cands:
        raise Unsupported("no tile fits this GPU's on-chip memory")
    return cands[0], cands[:limit]


# ------------------------------------------------------------------ Triton source emission
def emit_triton(spec: KernelSpec, name: str) -> str:
    """Triton source for the spec. Widths that are not powers of two are padded and masked."""
    if spec.shape == "mixed":
        return _emit_mixed(spec, name)
    P = len(spec.score_parts)
    L = []
    w = L.append
    w("import triton")
    w("import triton.language as tl")
    w("")
    w("")
    w(f"# Generated by the bytes-first compiler for: {spec.model}")
    for nline in spec.notes:
        w(f"# - {nline}")
    reuse = spec.value_reuses_part
    args = ", ".join([f"Q{i}" for i in range(P)] + [f"C{i}" for i in range(P)] + ([] if reuse is not None else ["CV"]) +
                     ["MidO", "MidM", "MidL", "n_tokens", "split_len", "heads_per_group", "sm_scale"])
    consts = ", ".join([f"W{i}: tl.constexpr, D{i}: tl.constexpr" for i in range(P)] +
                       ["WV: tl.constexpr", "DV: tl.constexpr", "HB: tl.constexpr", "BLOCK_N: tl.constexpr",
                        "SPLITS: tl.constexpr", "HEAD_BLOCKS: tl.constexpr"])
    w("@triton.jit")
    w(f"def {name}_partial({args}, {consts}):")
    w("    pid = tl.program_id(0)")
    w("    sid = tl.program_id(1)")
    w("    g = pid // HEAD_BLOCKS")
    w("    hb = pid % HEAD_BLOCKS")
    w("    offs_hl = hb * HB + tl.arange(0, HB)")
    w("    hmask = offs_hl < heads_per_group")
    w("    offs_h = g * heads_per_group + offs_hl")
    for i in range(P):
        w(f"    d{i} = tl.arange(0, D{i})")
        w(f"    q{i} = tl.load(Q{i} + offs_h[:, None] * W{i} + d{i}[None, :], mask=hmask[:, None] & (d{i}[None, :] < W{i}), other=0.0)")
    w("    dv = tl.arange(0, DV)")
    w("    m_i = tl.full([HB], float('-inf'), tl.float32)")
    w("    l_i = tl.zeros([HB], tl.float32)")
    w("    acc = tl.zeros([HB, DV], tl.float32)")
    w("    start = sid * split_len")
    w("    end = tl.minimum(start + split_len, n_tokens)")
    w("    for t in range(start, end, BLOCK_N):")
    w("        offs_n = t + tl.arange(0, BLOCK_N)")
    w("        nmask = offs_n < end")
    terms = []
    for i in range(P):
        w(f"        c{i} = tl.load(C{i} + (g * n_tokens + offs_n[:, None]) * W{i} + d{i}[None, :], mask=nmask[:, None] & (d{i}[None, :] < W{i}), other=0.0)")
        terms.append(f"tl.dot(q{i}, tl.trans(c{i}))")
    w(f"        s = ({' + '.join(terms)}) * sm_scale")
    if spec.softcap:
        w(f"        s = {float(spec.softcap)!r} * (1.0 - 2.0 / (tl.exp(2.0 * s) + 1.0))  # soft-cap: c * tanh(s)")
    w("        s = tl.where(nmask[None, :], s, float('-inf'))")
    w("        m_new = tl.maximum(m_i, tl.max(s, 1))")
    w("        alpha = tl.exp(m_i - m_new)")
    w("        p = tl.exp(s - m_new[:, None])")
    w("        l_i = l_i * alpha + tl.sum(p, 1)")
    if reuse is not None:
        if spec.value_width != spec.score_parts[reuse][1]:
            raise Unsupported("value reads part of a score tile; slicing not emitted yet")
        vt = f"c{reuse}"
        w(f"        # value tile = score tile c{reuse}, already loaded: no second read from memory")
    else:
        w("        vt = tl.load(CV + (g * n_tokens + offs_n[:, None]) * WV + dv[None, :], mask=nmask[:, None] & (dv[None, :] < WV), other=0.0)")
        vt = "vt"
    w(f"        acc = acc * alpha[:, None] + tl.dot(p.to({vt}.dtype), {vt})")
    w("        m_i = m_new")
    w("    o_ptr = (offs_h[:, None] * SPLITS + sid) * DV + dv[None, :]")
    w("    tl.store(MidO + o_ptr, acc, mask=hmask[:, None])")
    w("    tl.store(MidM + offs_h * SPLITS + sid, m_i, mask=hmask)")
    w("    tl.store(MidL + offs_h * SPLITS + sid, l_i, mask=hmask)")
    w("")
    w("")
    _emit_combine(w, name, spec.sinks)
    return "\n".join(L) + "\n"


def _emit_combine(w, name, sinks=False):
    w("@triton.jit")
    if sinks:  # [option d] extra per-head logit (log-sum-exp of the sinks) in the denominator only
        w(f"def {name}_combine(MidO, MidM, MidL, Out, Sink, DV: tl.constexpr, SPLITS: tl.constexpr):")
        w("    h = tl.program_id(0)")
        w("    s = tl.arange(0, SPLITS)")
        w("    dv = tl.arange(0, DV)")
        w("    m = tl.load(MidM + h * SPLITS + s)")
        w("    l = tl.load(MidL + h * SPLITS + s)")
        w("    sk = tl.load(Sink + h)")
        w("    m_max = tl.maximum(tl.max(m, 0), sk)")
        w("    wgt = tl.where(l > 0, tl.exp(m - m_max), 0.0)")
        w("    o = tl.load(MidO + (h * SPLITS + s[:, None]) * DV + dv[None, :])")
        w("    out = tl.sum(o * wgt[:, None], 0) / (tl.sum(l * wgt, 0) + tl.exp(sk - m_max))")
        w("    tl.store(Out + h * DV + dv, out)")
        return
    w(f"def {name}_combine(MidO, MidM, MidL, Out, DV: tl.constexpr, SPLITS: tl.constexpr):")
    w("    h = tl.program_id(0)")
    w("    s = tl.arange(0, SPLITS)")
    w("    dv = tl.arange(0, DV)")
    w("    m = tl.load(MidM + h * SPLITS + s)")
    w("    l = tl.load(MidL + h * SPLITS + s)")
    w("    m_max = tl.max(m, 0)")
    w("    wgt = tl.where(l > 0, tl.exp(m - m_max), 0.0)")
    w("    o = tl.load(MidO + (h * SPLITS + s[:, None]) * DV + dv[None, :])")
    w("    out = tl.sum(o * wgt[:, None], 0) / tl.sum(l * wgt, 0)")
    w("    tl.store(Out + h * DV + dv, out)")


def _emit_mixed(spec: KernelSpec, name: str) -> str:
    """Kernel shape for caches with different sharing. A program owns HBR consecutive heads (HB rows, padded).
    Shared score caches (one slice for the whole program): tile [BLOCK_N, D] loaded once, tl.dot with the
    [HB, D] queries. Per-head score caches: [HB, BLOCK_N, BLOCK_D] chunks, multiply-and-sum over the width.
    Shared value cache: tile [BLOCK_N, WV] loaded once per program, tl.dot(p, v)."""
    P = len(spec.score_parts)
    shared = [i for i in range(P) if spec.part_share[i] > 1]
    perhead = [i for i in range(P) if spec.part_share[i] == 1]
    reuse = spec.value_reuses_part
    if reuse is not None and spec.part_share[reuse] == 1:
        raise Unsupported("value reuses a per-head score cache; not emitted")
    if reuse is not None and spec.value_width != spec.score_parts[reuse][1]:
        raise Unsupported("value reads part of a score tile; slicing not emitted yet")
    L = []
    w = L.append
    w("import triton")
    w("import triton.language as tl")
    w("")
    w("")
    w(f"# Generated by the bytes-first compiler for: {spec.model}")
    for nline in spec.notes:
        w(f"# - {nline}")
    args = ", ".join([f"Q{i}" for i in range(P)] + [f"C{i}" for i in range(P)] + ([] if reuse is not None else ["CV"]) +
                     ["MidO", "MidM", "MidL", "n_tokens", "split_len", "n_heads", "sm_scale"])
    consts = []
    for i in range(P):
        consts.append(f"W{i}: tl.constexpr, S{i}: tl.constexpr")
        consts.append(f"D{i}: tl.constexpr" if i in shared else f"DC{i}: tl.constexpr, NC{i}: tl.constexpr")
    consts += ["WV: tl.constexpr", "DV: tl.constexpr", "SV: tl.constexpr", "HB: tl.constexpr", "HBR: tl.constexpr",
               "BLOCK_N: tl.constexpr", "SPLITS: tl.constexpr"]
    w("@triton.jit")
    w(f"def {name}_partial({args}, {', '.join(consts)}):")
    w("    pid = tl.program_id(0)")
    w("    sid = tl.program_id(1)")
    w("    offs_hl = tl.arange(0, HB)")
    w("    h0 = pid * HBR")
    w("    offs_h = h0 + offs_hl")
    w("    hmask = (offs_hl < HBR) & (offs_h < n_heads)")
    for i in shared:
        w(f"    sl{i} = h0 // S{i}  # one slice of cache {i} for every head of this program")
        w(f"    d{i} = tl.arange(0, D{i})")
        w(f"    q{i} = tl.load(Q{i} + offs_h[:, None] * W{i} + d{i}[None, :], mask=hmask[:, None] & (d{i}[None, :] < W{i}), other=0.0)")
    for i in perhead:
        w(f"    hs{i} = offs_h // S{i}  # each head reads its own slice of cache {i}")
    if reuse is None:
        w("    slv = h0 // SV")
    w("    dv = tl.arange(0, DV)")
    w("    m_i = tl.full([HB], float('-inf'), tl.float32)")
    w("    l_i = tl.zeros([HB], tl.float32)")
    w("    acc = tl.zeros([HB, DV], tl.float32)")
    w("    start = sid * split_len")
    w("    end = tl.minimum(start + split_len, n_tokens)")
    w("    for t in range(start, end, BLOCK_N):")
    w("        offs_n = t + tl.arange(0, BLOCK_N)")
    w("        nmask = offs_n < end")
    w("        s = tl.zeros([HB, BLOCK_N], tl.float32)")
    for i in shared:
        w(f"        c{i} = tl.load(C{i} + (sl{i} * n_tokens + offs_n[:, None]) * W{i} + d{i}[None, :], mask=nmask[:, None] & (d{i}[None, :] < W{i}), other=0.0)")
        w(f"        s += tl.dot(q{i}, tl.trans(c{i}))")
    for i in perhead:
        w(f"        for k in tl.static_range(NC{i}):")
        w(f"            dd = k * DC{i} + tl.arange(0, DC{i})")
        w(f"            qc = tl.load(Q{i} + offs_h[:, None] * W{i} + dd[None, :], mask=hmask[:, None] & (dd[None, :] < W{i}), other=0.0)")
        w(f"            cc = tl.load(C{i} + (hs{i}[:, None, None] * n_tokens + offs_n[None, :, None]) * W{i} + dd[None, None, :],")
        w(f"                         mask=hmask[:, None, None] & nmask[None, :, None] & (dd[None, None, :] < W{i}), other=0.0)")
        w("            s += tl.sum(qc.to(tl.float32)[:, None, :] * cc.to(tl.float32), 2)")
    w("        s = s * sm_scale")
    if spec.softcap:
        w(f"        s = {float(spec.softcap)!r} * (1.0 - 2.0 / (tl.exp(2.0 * s) + 1.0))  # soft-cap: c * tanh(s)")
    w("        s = tl.where(nmask[None, :], s, float('-inf'))")
    w("        m_new = tl.maximum(m_i, tl.max(s, 1))")
    w("        alpha = tl.exp(m_i - m_new)")
    w("        p = tl.exp(s - m_new[:, None])")
    w("        l_i = l_i * alpha + tl.sum(p, 1)")
    if reuse is not None:
        vt = f"c{reuse}"
        w(f"        # value tile = score tile c{reuse}, already loaded: no second read from memory")
    else:
        w("        vt = tl.load(CV + (slv * n_tokens + offs_n[:, None]) * WV + dv[None, :], mask=nmask[:, None] & (dv[None, :] < WV), other=0.0)")
        vt = "vt"
    w(f"        acc = acc * alpha[:, None] + tl.dot(p.to({vt}.dtype), {vt})")
    w("        m_i = m_new")
    w("    o_ptr = (offs_h[:, None] * SPLITS + sid) * DV + dv[None, :]")
    w("    tl.store(MidO + o_ptr, acc, mask=hmask[:, None])")
    w("    tl.store(MidM + offs_h * SPLITS + sid, m_i, mask=hmask)")
    w("    tl.store(MidL + offs_h * SPLITS + sid, l_i, mask=hmask)")
    w("")
    w("")
    _emit_combine(w, name, spec.sinks)
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ host side: query prep, launch, output prep
def launch_args(spec: KernelSpec, cfg: TileConfig, n: int):
    """Grid, runtime ints and constexprs of the partial kernel (shared by run_compiled and precompile.py)."""
    S, DV = cfg.SPLITS, _p2(spec.value_width)
    split_len = math.ceil(math.ceil(n / S) / cfg.BLOCK_N) * cfg.BLOCK_N
    opts = {k: getattr(cfg, k) for k in ("num_warps", "num_stages") if getattr(cfg, k, None) is not None}
    if spec.shape == "uniform":
        head_blocks = math.ceil(spec.heads_per_group / cfg.HB)
        dims = {}
        for i, (_, wd) in enumerate(spec.score_parts):
            dims[f"W{i}"], dims[f"D{i}"] = wd, _p2(wd)
        consts = dict(dims, WV=spec.value_width, DV=DV, HB=cfg.HB, BLOCK_N=cfg.BLOCK_N, SPLITS=S, HEAD_BLOCKS=head_blocks)
        return (spec.groups * head_blocks, S), [n, split_len, spec.heads_per_group], consts, opts
    hbr = cfg.HBR or min(cfg.HB, spec.heads)
    consts = {}
    for i, (_, wd) in enumerate(spec.score_parts):
        consts[f"W{i}"], consts[f"S{i}"] = wd, spec.part_share[i]
        if spec.part_share[i] > 1:
            consts[f"D{i}"] = _p2(wd)
        else:
            consts[f"DC{i}"], consts[f"NC{i}"] = cfg.BLOCK_D, math.ceil(wd / cfg.BLOCK_D)
    consts.update(WV=spec.value_width, DV=DV, SV=spec.value_share, HB=cfg.HB, HBR=hbr, BLOCK_N=cfg.BLOCK_N, SPLITS=S)
    return (math.ceil(spec.heads / hbr), S), [n, split_len, spec.heads], consts, opts


def cache_slices(model: Model, spec: KernelSpec):
    """[(base, share)] for every cache the kernel reads, in argument order."""
    out = [(b, s) for (b, _), s in zip(spec.score_parts, spec.part_share or [spec.heads_per_group] * len(spec.score_parts))]
    if spec.value_reuses_part is None:
        out.append((spec.value_cache, spec.value_share or spec.heads_per_group))
    return out


class _Slices:
    """[option b] Sequence of cache slices made on demand (len, index, iterate)."""
    def __init__(self, count, make):
        self.count, self.make = count, make
    def __len__(self):
        return self.count
    def __getitem__(self, i):
        if not 0 <= i < self.count:
            raise IndexError(i)
        return self.make(i)


def run_compiled(model: Model, plan: Plan, spec: KernelSpec, cfg: TileConfig, env, kernels, n: int,
                 dtype=np.float32, make=None, get=None, launch_only=False, make_in=None, make_stack=None,
                 layouts=None):
    """make: numpy array -> device tensor (default: numpy stand-in for the CPU interpreter);
    get: device tensor -> numpy. launch_only returns a closure that only launches the kernels (for timing).
    make_stack: optional sequence-of-slices -> device tensor [slices, n, width] (avoids a host-side stacked copy).
    layouts: optional dict reusing laid-out caches between calls with the same model, n and inputs."""
    if make is None:
        # default: CPU torch tensors, for Triton's interpreter (TRITON_INTERPRET=1); pass make/get for a GPU
        import torch
        make, get = (lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))), (lambda t: t.numpy())
    T = make
    TI = make_in or make
    stack = make_stack or (lambda arrs: TI(np.stack(list(arrs))))
    P = len(spec.score_parts)
    # query prep: token-independent prefix of each score chain, once per step
    Q = []
    for i in range(P):
        rows = []
        for h in range(model.heads):
            f, t = plan.score_chains[h][i]
            pre = f[:-1]
            v = env[pre[0].name]
            for x in pre[1:]:
                v = v @ env[x.name]
            rows.append(np.asarray(v).reshape(-1))
        Q.append(TI(np.stack(rows).astype(np.float32)))

    # cached tensors, laid out [slice, token, width]: once per distinct slice (heads s*share .. (s+1)*share-1)
    def cache_of(base, h):
        sl = model.nodes[base].slice(h)
        return np.asarray(env[f"cache:{base}" + ("" if sl is None else f".{sl}")]).reshape(n, -1)
    # [local change] cast each slice to float32 before stacking instead of after (same values, less host memory)
    # [option b] slices are produced one at a time (a 128-slice cache at 16k tokens is 1.6 GB as float32 on the
    # host), and `layouts` (optional dict) keeps laid-out caches across calls: the layout depends only on the
    # cache and its sharing, not on the tile, so autotuning several tiles builds it once.
    def build(b, share):
        if layouts is not None and (b, share) in layouts:
            return layouts[(b, share)]
        t = stack(_Slices(model.heads // share, lambda s: cache_of(b, s * share).astype(np.float32)))
        if layouts is not None:
            layouts[(b, share)] = t
        return t
    bufs = [build(b, share) for b, share in cache_slices(model, spec)]
    C, extra = bufs[:P], bufs[P:]
    H, S, DV = model.heads, cfg.SPLITS, _p2(spec.value_width)
    MidO, MidM, MidL = T(np.zeros((H, S, DV), np.float32)), T(np.zeros((H, S), np.float32)), T(np.zeros((H, S), np.float32))
    Out = T(np.zeros((H, DV), np.float32))
    Sink = (T(np.asarray(model.sink_lse, np.float32)),) if spec.sinks else ()
    grid, ints, consts, opts = launch_args(spec, cfg, n)
    partial, combine = kernels

    def launch():
        partial[grid](*Q, *C, *extra, MidO, MidM, MidL, *ints, float(spec.scale), **consts, **opts)
        combine[(H,)](MidO, MidM, MidL, Out, *Sink, DV=DV, SPLITS=S)
    if launch_only:
        return launch, dict(Q=Q, C=C, extra=extra)
    launch()
    # output prep: token-independent factors in front of the value sum
    outs = []
    for h in range(H):
        lead = plan.out_chains[h][0]
        o = np.asarray(get(Out), dtype=np.float64)[h, :spec.value_width].reshape(-1, 1)
        for x in reversed(lead):
            o = env[x.name] @ o
        outs.append(o.reshape(-1))
    return np.stack(outs)


# ------------------------------------------------------------------ [option f] batched decode over paged caches
def emit_triton_paged(spec: KernelSpec, name: str) -> str:
    """[option f] Batched variant of the uniform kernel shape: B sequences of different lengths, caches in pages.
    Each score part (and the value cache, unless it reuses a score tile) is read through strides
    (page, token-in-page, group) and a shared block table, so it can sit in any paged buffer, including a
    vLLM-style [pages, PAGE, groups, width] buffer or a column slice of one. Same maths as emit_triton."""
    if spec.shape != "uniform":
        raise Unsupported("paged/batched form emitted for the uniform kernel shape only")
    P = len(spec.score_parts)
    reuse = spec.value_reuses_part
    if reuse is not None and spec.value_width != spec.score_parts[reuse][1]:
        raise Unsupported("value reads part of a score tile; slicing not emitted yet")
    L = []
    w = L.append
    w("import triton")
    w("import triton.language as tl")
    w("")
    w("")
    w(f"# Generated by the bytes-first compiler for: {spec.model} (batched, paged)")
    for nline in spec.notes:
        w(f"# - {nline}")
    bufs = [f"C{i}" for i in range(P)] + ([] if reuse is not None else ["CV"])
    strides = []
    for c in bufs:
        strides += [f"{c}_sp", f"{c}_st", f"{c}_sg"]
    args = ", ".join([f"Q{i}" for i in range(P)] + bufs + ["BT", "SeqLens", "MidO", "MidM", "MidL", "bt_stride",
                     "heads_per_group"] + strides + ["sm_scale"])
    consts = ", ".join([f"W{i}: tl.constexpr, D{i}: tl.constexpr" for i in range(P)] +
                       ["WV: tl.constexpr", "DV: tl.constexpr", "HB: tl.constexpr", "BLOCK_N: tl.constexpr",
                        "SPLITS: tl.constexpr", "HEAD_BLOCKS: tl.constexpr", "GROUPS: tl.constexpr",
                        "NH: tl.constexpr", "PAGE: tl.constexpr"])
    w("@triton.jit")
    w(f"def {name}_partial({args}, {consts}):")
    w("    pid = tl.program_id(0)")
    w("    sid = tl.program_id(1)")
    w("    b = pid // (GROUPS * HEAD_BLOCKS)")
    w("    r = pid % (GROUPS * HEAD_BLOCKS)")
    w("    g = r // HEAD_BLOCKS")
    w("    hb = r % HEAD_BLOCKS")
    w("    offs_hl = hb * HB + tl.arange(0, HB)")
    w("    hmask = offs_hl < heads_per_group")
    w("    offs_h = g * heads_per_group + offs_hl")
    w("    n_tokens = tl.load(SeqLens + b)")
    w("    split_len = tl.cdiv(tl.cdiv(n_tokens, SPLITS), BLOCK_N) * BLOCK_N")
    for i in range(P):
        w(f"    d{i} = tl.arange(0, D{i})")
        w(f"    q{i} = tl.load(Q{i} + (b * NH + offs_h[:, None]) * W{i} + d{i}[None, :], mask=hmask[:, None] & (d{i}[None, :] < W{i}), other=0.0)")
    w("    dv = tl.arange(0, DV)")
    w("    m_i = tl.full([HB], float('-inf'), tl.float32)")
    w("    l_i = tl.zeros([HB], tl.float32)")
    w("    acc = tl.zeros([HB, DV], tl.float32)")
    w("    start = sid * split_len")
    w("    end = tl.minimum(start + split_len, n_tokens)")
    w("    for t in range(start, end, BLOCK_N):")
    w("        offs_n = t + tl.arange(0, BLOCK_N)")
    w("        nmask = offs_n < end")
    w("        page = tl.load(BT + b * bt_stride + offs_n // PAGE, mask=nmask, other=0).to(tl.int64)")
    w("        tin = offs_n % PAGE")
    terms = []
    for i in range(P):
        w(f"        c{i} = tl.load(C{i} + (page * C{i}_sp + tin * C{i}_st + g * C{i}_sg)[:, None] + d{i}[None, :], mask=nmask[:, None] & (d{i}[None, :] < W{i}), other=0.0)")
        terms.append(f"tl.dot(q{i}, tl.trans(c{i}))")
    w(f"        s = ({' + '.join(terms)}) * sm_scale")
    if spec.softcap:
        w(f"        s = {float(spec.softcap)!r} * (1.0 - 2.0 / (tl.exp(2.0 * s) + 1.0))  # soft-cap: c * tanh(s)")
    w("        s = tl.where(nmask[None, :], s, float('-inf'))")
    w("        m_new = tl.maximum(m_i, tl.max(s, 1))")
    w("        alpha = tl.exp(m_i - m_new)")
    w("        p = tl.exp(s - m_new[:, None])")
    w("        l_i = l_i * alpha + tl.sum(p, 1)")
    if reuse is not None:
        vt = f"c{reuse}"
        w(f"        # value tile = score tile c{reuse}, already loaded: no second read from memory")
    else:
        w("        vt = tl.load(CV + (page * CV_sp + tin * CV_st + g * CV_sg)[:, None] + dv[None, :], mask=nmask[:, None] & (dv[None, :] < WV), other=0.0)")
        vt = "vt"
    w(f"        acc = acc * alpha[:, None] + tl.dot(p.to({vt}.dtype), {vt})")
    w("        m_i = m_new")
    w("    row = b * NH + offs_h")
    w("    tl.store(MidO + (row[:, None] * SPLITS + sid) * DV + dv[None, :], acc, mask=hmask[:, None])")
    w("    tl.store(MidM + row * SPLITS + sid, m_i, mask=hmask)")
    w("    tl.store(MidL + row * SPLITS + sid, l_i, mask=hmask)")
    w("")
    w("")
    # combine over rows b*NH+h; sink logit is per head (h = row % NH)
    w("@triton.jit")
    w(f"def {name}_combine(MidO, MidM, MidL, Out, {'Sink, ' if spec.sinks else ''}DV: tl.constexpr, SPLITS: tl.constexpr, NH: tl.constexpr):")
    w("    h = tl.program_id(0)")
    w("    s = tl.arange(0, SPLITS)")
    w("    dv = tl.arange(0, DV)")
    w("    m = tl.load(MidM + h * SPLITS + s)")
    w("    l = tl.load(MidL + h * SPLITS + s)")
    if spec.sinks:
        w("    sk = tl.load(Sink + h % NH)")
        w("    m_max = tl.maximum(tl.max(m, 0), sk)")
    else:
        w("    m_max = tl.max(m, 0)")
    w("    wgt = tl.where(l > 0, tl.exp(m - m_max), 0.0)")
    w("    o = tl.load(MidO + (h * SPLITS + s[:, None]) * DV + dv[None, :])")
    den = "tl.sum(l * wgt, 0)" + (" + tl.exp(sk - m_max)" if spec.sinks else "")
    w(f"    out = tl.sum(o * wgt[:, None], 0) / ({den})")
    w("    tl.store(Out + h * DV + dv, out)")
    return "\n".join(L) + "\n"


def launch_args_paged(spec: KernelSpec, cfg: TileConfig, batch: int, page: int):
    """[option f] Grid and constexprs of the batched paged partial kernel."""
    head_blocks = math.ceil(spec.heads_per_group / cfg.HB)
    consts = {}
    for i, (_, wd) in enumerate(spec.score_parts):
        consts[f"W{i}"], consts[f"D{i}"] = wd, _p2(wd)
    consts.update(WV=spec.value_width, DV=_p2(spec.value_width), HB=cfg.HB, BLOCK_N=cfg.BLOCK_N, SPLITS=cfg.SPLITS,
                  HEAD_BLOCKS=head_blocks, GROUPS=spec.groups, NH=spec.heads, PAGE=page)
    opts = {k: getattr(cfg, k) for k in ("num_warps", "num_stages") if getattr(cfg, k, None) is not None}
    return (batch * spec.groups * head_blocks, cfg.SPLITS), consts, opts
