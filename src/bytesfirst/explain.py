"""`aiec compile --explain`: print every decision the compiler made for a model, in order, with real numbers.
Generic: works for any model the front end accepts. Nothing here (or in the compiler) names a design such as MLA;
the plan comes from shapes, which factors depend on the token position, linearity, and byte counts."""
import itertools
import torch
from .byte_compiler import chain_dp, tree_str, plan_for, expand, ELEM, BW, PEAK


def _shape(o):
    if isinstance(o, torch.Tensor):
        return "x".join(map(str, o.shape))
    if isinstance(o, (tuple, list)):
        return "(" + ", ".join(_shape(x) for x in o if isinstance(x, (torch.Tensor, tuple, list))) + ")"
    return ""


def _all_orders(f, n):
    """Cost of every bracketing of a chain (<= 4 factors), using the same rule as the DP."""
    def go(i, j):
        if i == j:
            yield 0.0, i
            return
        for k in range(i, j):
            for cl, tl_ in go(i, k):
                for cr, tr_ in go(k + 1, j):
                    pt = any(x.per_token for x in f[i:j + 1][:k - i + 1]) or any(x.per_token for x in f[k + 1:j + 1])
                    mult = n if pt else 1
                    yield cl + cr + 2.0 * f[i].rows * f[k].cols * f[j].cols * mult, (tl_, tr_)
    return sorted(go(0, len(f) - 1), key=lambda x: x[0]) if len(f) <= 4 else []


def explain(tr, ir, plans, spec, src, n=32768, gpu=None, p=print):
    m = ir.model
    H = m.heads
    bar = lambda t: p(f"\n{'=' * 100}\n{t}\n{'=' * 100}")

    bar(f"1. TRACE: the ops the library's own attention code ran for one decode step ({len(tr.recs)} recorded)")
    p("   (only ops whose output carries the hidden state; module path, op, output shape)")
    for r in tr.recs:
        sh = _shape(r.out)
        if sh:
            p(f"   {r.idx:3d}  {(r.module or '-')[-28:]:28s} {r.name:28s} -> {sh}")

    bar("2. IR: per-past-token tensors (nodes) the front end derived, and how each head reads them")
    p("   [j] marks a factor that depends on the token position (e.g. a RoPE rotation); it cannot be precomputed once.")
    for name, nd in m.nodes.items():
        fs = nd.factors(0) if nd.factors else []
        chain = " @ ".join(f"{x.name}{'[j]' if x.per_token else ''}({x.rows}x{x.cols})" for x in fs)
        slices = [nd.slice(h) for h in range(H)]
        share = "all heads share one copy" if slices[0] is None else f"{len(set(slices))} slices, {H // len(set(slices))} head(s) each"
        p(f"   {name:30s} {nd.width:5d} per token   = {chain or '(input)'}{(' @ ' + nd.parent) if nd.parent else ''}   [{share}]")
    p("   score(head h) = " + "  +  ".join(f"{q.name}({q.rows}x{q.cols}) . {nd}" for q, nd in m.score_terms(0)))
    p(f"   value(head h) = {m.out_node}       softmax scale {m.scale:.6g}")

    bar(f"3. CACHE CANDIDATES: every set of nodes, can it produce all scores and values? cost at {n} tokens (one layer)")
    p(f"   roofline used for ranking: time = max(bytes / {BW / 1e12:.2f} TB/s, flops / {PEAK / 1e12:.0f} TFLOP/s)  (generic constants;")
    p("   the tile search later uses THIS GPU's measured numbers)")
    names = list(m.nodes)
    rows, bad = [], []
    for r in range(1, len(names) + 1):
        for combo in itertools.combinations(names, r):
            cs = frozenset(combo)
            pl = plan_for(m, cs, n)
            if pl is None:
                missing = [nd for _, nd in m.score_terms(0) if expand(m, nd, 0, cs) is None]
                if expand(m, m.out_node, 0, cs) is None:
                    missing.append(m.out_node + " (value)")
                bad.append((combo, missing))
            else:
                rows.append(pl)
    rows.sort(key=lambda q: (q.time, q.cache_elems, q.flops))
    p(f"   {len(rows)} valid, {len(bad)} invalid")
    p(f"   {'rank':>4s}  {'cached per token':64s} {'B/token':>8s} {'MB/step':>8s} {'GFLOP':>7s} {'time us':>8s}")
    for i, q in enumerate(rows):
        d = " + ".join(f"{c}({m.nodes[c].width})" for c in sorted(q.cache))
        p(f"   {i + 1:4d}  {d[:64]:64s} {q.cache_elems * ELEM:8d} {q.bytes / 1e6:8.1f} {q.flops / 1e9:7.2f} {q.time * 1e6:8.2f}"
          + ("  <= WINNER" if i == 0 else ""))
    p("   invalid sets (first 12), with what cannot be computed from them:")
    for combo, miss in bad[:12]:
        p(f"     {' + '.join(combo)[:70]:70s} -> cannot produce {', '.join(miss)}")
    best = plans[0]
    perhead = [q for q in rows if all(m.nodes[c].slice(0) is not None or m.nodes[c].width < 128 for c in q.cache)
               and any(m.nodes[c].slice(0) is not None for c in q.cache)]
    if perhead:
        q = perhead[0]
        p(f"   best plan that stores per-head keys/values: {' + '.join(sorted(q.cache))} = {q.cache_elems * ELEM} B/token, "
          f"{q.cache_elems / best.cache_elems:.1f}x the winner's {best.cache_elems * ELEM} B/token")

    bar("4. REASSOCIATION: order of each score product (DP; any product that touches a [j] factor costs n times)")
    for i, (f, t) in enumerate(best.score_chains[0]):
        p(f"   score term {i}, head 0: chosen  {tree_str(t, f)}")
        for c, tt in _all_orders(f, n):
            p(f"       {tree_str(tt, f):60s} {c / 1e6:10.1f} MFLOP" + ("   <= chosen" if tt == t else ""))
    # what if a cache sits before a per-token factor (e.g. un-rotated key)?
    for q in rows[1:4]:
        for i, (f, t) in enumerate(q.score_chains[0]):
            if any(x.per_token and not x.name.startswith("cache:") for x in f):
                p(f"   for comparison, candidate '{' + '.join(sorted(q.cache))}' has score term {tree_str(t, f)}:")
                p(f"       the [j] factor sits between the query and the cache, so nothing can be folded past it: "
                  f"{q.flops / 1e9:.2f} GFLOP vs {best.flops / 1e9:.2f} for the winner (same bytes -> loses the tie on flops)")
                break

    bar("5. LINEARITY: value = sum_j p_j * (chain @ cache[j]); token-independent factors move out of the sum")
    lead, rest, _, _ = best.out_chains[0]
    if lead:
        Wr = lead[0].rows
        inner = rest[0].rows
        before = 2.0 * Wr * inner * n + 2.0 * Wr * n
        after = 2.0 * inner * n + 2.0 * Wr * inner
        p(f"   value chain head 0: {' @ '.join(x.name + f'({x.rows}x{x.cols})' for x in lead)} @ {rest[0].name}[j]")
        p(f"   inside the sum : {before / 1e6:9.1f} MFLOP  (apply {lead[0].name} to every past token)")
        p(f"   hoisted out    : {after / 1e6:9.1f} MFLOP  (sum the {inner}-wide cache rows, apply {lead[0].name} once)")
    else:
        p("   nothing to hoist: the value is read from the cache directly")

    bar("6. KERNEL SPEC")
    for nline in spec.notes:
        p(f"   - {nline}")
    p(f"   query prep (once per step, outside the kernel): " + ", ".join(
        f"Q{i} = {spec.heads}x{w} (token-independent prefix of score term {i})" for i, (_, w) in enumerate(spec.score_parts)))
    p(f"   kernel reads per token: " + " + ".join(f"{b}({w})" for b, w in spec.score_parts)
      + ("" if spec.value_reuses_part is not None else f" + {spec.value_cache}({spec.value_width})") + " values")
    if lead:
        p(f"   output prep (once per step): {' @ '.join(x.name for x in lead)} applied to the {spec.value_width}-wide kernel output per head")

    bar("7. GENERATED TRITON (key lines)")
    notes = {"tl.load(Q": "query rows for this program's heads (from the query prep)",
             "c0 = tl.load": "tile of cached part 0 for BLOCK_N past tokens (read from memory once)",
             "c1 = tl.load": "tile of cached part 1 for the same tokens",
             "c2 = tl.load": "tile of cached part 2",
             "s = (": "scores for every head of the group: tensor-core dots, one per cached part",
             "s = 5": "soft-cap", "m_new =": "online softmax: running max", "alpha =": "online softmax: rescale factor",
             "p = tl.exp": "online softmax: probabilities", "vt = tl.load": "value tile (separate cache)",
             "value tile =": "the value IS a score tile already in registers: no second read",
             "acc = acc": "accumulate probabilities x values", "tl.store(MidO": "partial result of this split",
             "out = tl.sum": "combine kernel: merge the splits with their log-sum-exp weights"}
    for line in src.splitlines():
        s = line.strip()
        for k, v in notes.items():
            if s.startswith(k) or (k in s and k.startswith("tl.")):
                p(f"   {s[:118]}\n        ^ {v}")
                break
    if gpu:
        p(f"\n   (tiles are chosen next for this GPU: {gpu.get('name')}, {gpu.get('hbm_bw', 0) / 1e9:.0f} GB/s measured)")
