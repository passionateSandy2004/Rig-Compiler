"""aiec: model code + config -> verified, tuned attention-decode kernel package. No hand-written model description.

  aiec fetch [slug ...]                 (config.json files of the tested models, pinned revisions)
  aiec compile <config.json | model dir | hf-model-id> [--download] [--revision R] [--layer L]
                         [--no-speed] [--explain] [--lengths 4096,32768] [--runs 2]

Steps (each recorded in packages_auto/<slug>/report.json):
  1. front end   the library's own attention module for one decoder layer (random fp32 weights), traced; IR
                 derived from the recorded math (trace_frontend.py). Unsupported features stop here, named.
  2. plan        bytes-first compiler (byte_compiler.py): which tensors to cache, chain order, hoisting.
  3. kernel      Triton source for the plan (codegen.py), tiles searched for this GPU (gpu_desc.json).
  4. verify      the compiled kernels against THE LIBRARY MODULE ITSELF, one decode step (the last token of a
                 forward with n+1 tokens): fp32 and bf16 inputs at 200 and 2048 past tokens, same weights
                 (read from the module's parameters), compared at the attention output before o_proj.
  5. tune+bench  on-device autotune over the compiler's tile candidates; speed vs a naive expanded-KV engine
                 and vs the library module's own decode step (default attention implementation, its own cache).
"""
import argparse, gc, json, math, os, statistics, sys, time
from dataclasses import asdict

HERE = os.getcwd()  # inputs/outputs (gpu_desc.json, packages, results) live in the working directory
os.environ.setdefault("AIE_GPU_DESC", os.path.join(HERE, "gpu_desc.json"))
import numpy as np
import torch

_GPU_NAMES = ("GPU", "dev", "load", "f32_make", "getter", "bf16_make", "stack_on_device", "time_fn", "speed_at")


def _use_gpu():
    """Import bytesfirst.gpu (measures or loads this GPU's description) only when a command needs the GPU,
    so `aiec --help` and `aiec fetch` do not touch it."""
    from . import gpu
    globals().update({k: getattr(gpu, k) for k in _GPU_NAMES})

from . import trace_frontend as tf
from . import precompile as pc
from .byte_compiler import compile_model, tree_str, ELEM
from .codegen import (spec_from_plan, search_tiles, emit_triton, run_compiled, TileConfig, Unsupported as CGUnsupported)
from triton.runtime.jit import MockTensor

pc.F32, pc.BF16 = MockTensor(torch.float32), MockTensor(torch.bfloat16)
THRESH = {"fp32": 5e-3, "bf16": 2e-2}


def _slug(s):
    return tf._san(os.path.splitext(os.path.basename(s.rstrip("/\\")))[0] if os.path.exists(s) else s.replace("/", "__")).lower()


def _cfgd(c):
    return {k: v for k, v in asdict(c).items()}


def library_decode_fn(attn, rotary, cfg, n, scale_heads=(1, 1.0), dtype=torch.bfloat16, impl="sdpa"):
    """The library module's own decode step on the GPU: one new token attending to a cache of n tokens, using the
    library's default attention implementation and its own static cache (filled with random keys/values)."""
    import copy
    from transformers import StaticCache
    c2 = copy.deepcopy(cfg)
    c2.num_hidden_layers = 1
    if hasattr(c2, "layer_types") and c2.layer_types:
        c2.layer_types = [c2.layer_types[attn.layer_idx]]
    c2._attn_implementation = impl
    m = copy.deepcopy(attn).to(dev, dtype)
    m.layer_idx = 0
    m.config = c2
    cache = StaticCache(config=c2, max_cache_len=n + 1)
    hid = next(p for p in m.parameters() if p.dim() == 2).shape[1]
    # learn the cache layout by one real step on 1 token, then fill it with random keys/values
    x1 = torch.randn(1, 1, hid, device=dev, dtype=dtype)
    rot = rotary.to(dev)
    cast = lambda pe: tuple(cast(t) for t in pe) if isinstance(pe, tuple) else (pe.to(dtype) if pe.is_floating_point() else pe)
    with torch.no_grad():
        pe0 = cast(rot(x1, torch.zeros(1, 1, dtype=torch.long, device=dev)))
        m(x1, position_embeddings=pe0, attention_mask=None, past_key_values=cache)
        lay = cache.layers[0]
        lay.keys.normal_(); lay.values.normal_()
        pen = cast(rot(x1, torch.full((1, 1), n, dtype=torch.long, device=dev)))

    def fn():  # the new token is written at position n; it attends to all n+1 positions
        lay.cumulative_length.fill_(n)
        return m(x1, position_embeddings=pen, attention_mask=None, past_key_values=cache)

    # the library's attention core alone (its default attention function on its own cache layout)
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    core_f = ALL_ATTENTION_FUNCTIONS[impl] if impl != "eager" else sys.modules[type(attn).__module__].eager_attention_forward
    qh = scale_heads[0]
    q = torch.randn(1, qh, 1, lay.keys.shape[-1], device=dev, dtype=dtype)
    core_fn = lambda: core_f(m, q, lay.keys, lay.values, None, scaling=scale_heads[1], dropout=0.0)
    cache_bytes = (lay.keys.numel() + lay.values.numel()) * lay.keys.element_size() * n / (n + 1)
    return fn, core_fn, cache_bytes


def verify(ir, attn, rotary, plan, spec, kern, cfgs, lengths=(200, 2048)):
    res = {}
    for n in lengths:
        env = tf.AutoEnv(ir, attn, rotary, n + 1)
        ref = np.stack(env.ref)
        for dname, mi in (("fp32", f32_make), ("bf16", bf16_make)):
            got = run_compiled(ir.model, plan, spec, cfgs[dname], env, kern, n + 1, make=f32_make, get=getter, make_in=mi,
                               make_stack=stack_on_device(torch.float32 if dname == "fp32" else torch.bfloat16))
            res[f"{dname}_{n}"] = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
            del got; torch.cuda.empty_cache()
        del env; gc.collect()
    return res, all(v < THRESH[k.split("_")[0]] for k, v in res.items())


def compile_cmd(a):
    _use_gpu()
    t0 = time.time()
    slug = _slug(a.model)
    pkg = os.path.join(HERE, a.out, slug)
    os.makedirs(pkg, exist_ok=True)
    rep = dict(model=a.model, slug=slug, transformers=__import__("transformers").__version__, torch=torch.__version__,
               gpu=GPU.get("name"), steps={})
    status = "ok"
    try:
        cfg, meta = tf.load_config(a.model, allow_download=a.download, revision=a.revision)
        layer = a.layer if a.layer is not None else meta["layer"]
        rep.update(config_source=meta.get("source"), revision=meta.get("revision"), model_type=meta["model_type"], layer=layer)
        attn, rotary, cfg2 = tf.build_module(cfg, layer)
        rep["module"] = f"{type(attn).__module__}.{type(attn).__name__}"
        tf.check_window(attn, cfg2, layer)
        tr = tf.trace_structure(attn, rotary)
        ir = tf.build_ir(tr, slug)
        rep["steps"]["front_end"] = dict(seconds=round(time.time() - t0, 1), recorded_ops=len(tr.recs), ir=ir.info)
        print("IR:", json.dumps(ir.info["score_terms"]), ir.info["value"], flush=True)
        plans = compile_model(ir.model, 32768)
        plan = plans[0]
        rep["steps"]["plan"] = dict(cache={c: ir.model.nodes[c].width for c in sorted(plan.cache)},
                                    cache_elems_per_token=plan.cache_elems, cache_bytes_per_token_bf16=plan.cache_elems * ELEM,
                                    score_chains_head0=[tree_str(t, f) for f, t in plan.score_chains[0]],
                                    value_factors_hoisted=len(plan.out_chains[0][0]), candidates=len(plans))
        print("plan:", rep["steps"]["plan"]["cache"], rep["steps"]["plan"]["score_chains_head0"], flush=True)
        spec = spec_from_plan(ir.model, plan)
        kpath = os.path.join(pkg, f"{slug}.py")
        open(kpath, "w").write(emit_triton(spec, slug))
        if getattr(a, "explain", False):
            from .explain import explain
            explain(tr, ir, plans, spec, open(kpath).read(), gpu=GPU)
        kern = load(kpath, slug)
        LIMIT = GPU["smem_per_sm"]
        log = []
        cfgs = {}
        for dname, tin, elem in (("fp32", pc.F32, 4), ("bf16", pc.BF16, 2)):
            best, cands = search_tiles(spec, GPU, 32768, elem=elem, limit=None)
            c, r = pc.first_fitting(spec, cands, kern, tin, LIMIT, log, f"check_{dname}")
            cfgs[dname] = c
            if dname == "bf16":
                first_choice = best
                speed_list = pc.speed_candidates(spec, GPU, cands, kern, tin, LIMIT, log)
        rep["steps"]["kernel"] = dict(shape=spec.shape, notes=spec.notes,
                                      sharing=dict(score_parts=[dict(cache=b, width=w, heads_per_slice=sh) for (b, w), sh in zip(spec.score_parts, spec.part_share)],
                                                   value=dict(cache=spec.value_cache, width=spec.value_width, heads_per_slice=spec.value_share)),
                                      check_tiles={d: _cfgd(c) for d, c in cfgs.items()}, model_first_choice=_cfgd(first_choice),
                                      autotune_list=[_cfgd(c) for c, _ in speed_list], log=log)
        res, ok = verify(ir, attn, rotary, plan, spec, kern, cfgs)
        if ok and ir.core.sink_lse is not None:
            # [option d] random sink parameters are too small to matter next to n scores (the check would pass
            # with the sinks left out): set them to ~log(n) +- 2 so they carry a real share of the softmax, re-trace
            # (the sink values are read from the graph) and verify again. The plan and kernel are unchanged.
            sres = {}
            orig = list(ir.model.sink_lse)
            for n in (200, 2048):
                with torch.no_grad():
                    for prm in tf.sink_parameters(tr, ir.core, attn):
                        prm.copy_(math.log(n) + 2 * torch.randn(prm.shape, generator=torch.Generator().manual_seed(n)))
                c2 = tf.find_core(tf.trace_structure(attn, rotary))
                ir.model.sink_lse = [float(c2.sink_lse[h]) for h in range(ir.core.heads)]
                r_s, ok_s = verify(ir, attn, rotary, plan, spec, kern, cfgs, lengths=(n,))
                sres.update({f"{k}_sink_stress": v for k, v in r_s.items()})
                ok = ok and ok_s
            res.update(sres)
            ir.model.sink_lse = orig
        rep["steps"]["verify"] = dict(rel_error=res, thresholds=THRESH, correct=ok,
                                      against=f"{rep['module']} forward (eager), attention output before the output projection")
        print("verify:", res, "PASS" if ok else "FAIL", flush=True)
        if not ok:
            status = "verification failed"
        elif not a.no_speed:
            del tr; gc.collect(); torch.cuda.empty_cache()
            sp = {}
            # [option d] the library's SDPA path has no soft-capping / sink logits: time its eager path then
            lib_impl = "eager" if (ir.core.softcap or ir.core.sink_lse is not None) else "sdpa"
            rep["library_attention_implementation"] = lib_impl
            top = [c for c, _ in speed_list]
            for n_req in [int(x) for x in a.lengths.split(",")]:
                n = n_req
                errs = []
                while True:
                    gc.collect(); torch.cuda.empty_cache()
                    try:
                        runs = [speed_at(ir.model, plan, spec, first_choice, top, kern, n) for _ in range(a.runs)]
                        fn, core_fn, lib_bytes = library_decode_fn(attn, rotary, cfg2, n, (ir.core.heads, ir.core.scale), impl=lib_impl)
                        lib = [time_fn(fn) for _ in range(3 * a.runs)]
                        libc = [time_fn(core_fn) for _ in range(3 * a.runs)]
                        del fn, core_fn; gc.collect(); torch.cuda.empty_cache()
                        break
                    except (torch.OutOfMemoryError, MemoryError, RuntimeError) as e:
                        if "out of memory" not in str(e).lower() and not isinstance(e, (torch.OutOfMemoryError, MemoryError)):
                            raise
                        errs.append(f"n={n}: {type(e).__name__}: {str(e)[:160]}")
                        runs = fn = core_fn = None
                        gc.collect(); torch.cuda.empty_cache()
                        if n // 2 < 2048:
                            raise
                        n //= 2
                gen = [r["generated_us"] for r in runs]
                best_run = min(runs, key=lambda r: r["generated_us"])
                d = dict(n=n, note=None if n == n_req else f"requested n={n_req}; out of memory, measured at n={n}", oom_errors=errs,
                         generated_us_median=round(statistics.median(gen), 1), generated_us_runs=gen,
                         generated_us_spread=[min(r["generated_us_spread"][0] for r in runs), max(r["generated_us_spread"][1] for r in runs)],
                         tiles=best_run["tiles"], model_first_choice=best_run["predicted_tiles"],
                         first_choice_is_winner=best_run["tiles"] == best_run["predicted_tiles"],
                         kernel_MB_read=best_run["kernel_MB_read"], cache_MB_stored=best_run["cache_MB_read_once"],
                         naive_us_median=round(statistics.median(r["naive_expanded_kv_us"] for r in runs), 1),
                         naive_cache_MB=best_run["naive_cache_MB"],
                         library_us_median=round(statistics.median(lib), 1), library_us_spread=[round(min(lib), 1), round(max(lib), 1)],
                         library_core_us_median=round(statistics.median(libc), 1),
                         library_core_us_spread=[round(min(libc), 1), round(max(libc), 1)],
                         library_cache_MB=round(lib_bytes / 1e6, 1), autotune=[r["autotune"] for r in runs])
                d["speedup_vs_naive"] = round(d["naive_us_median"] / d["generated_us_median"], 2)
                d["speedup_vs_library_step"] = round(d["library_us_median"] / d["generated_us_median"], 2)
                d["speedup_vs_library_core"] = round(d["library_core_us_median"] / d["generated_us_median"], 2)
                sp[str(n)] = d
                print(f"speed n={n}: {d['generated_us_median']} us (runs {gen}); naive {d['naive_us_median']}; library step {d['library_us_median']}, core {d['library_core_us_median']}",
                      flush=True)
            rep["steps"]["speed"] = sp
    except (tf.Unsupported, CGUnsupported) as e:
        status = f"unsupported: {e}"
    rep["status"] = status
    rep["seconds"] = round(time.time() - t0, 1)
    json.dump(rep, open(os.path.join(pkg, "report.json"), "w"), indent=1, default=str)
    if "steps" in rep and "plan" in rep["steps"]:
        json.dump(dict(ir=rep["steps"]["front_end"]["ir"], plan=rep["steps"]["plan"],
                       kernel=rep["steps"].get("kernel")), open(os.path.join(pkg, "plan.json"), "w"), indent=1, default=str)
    print(f"{slug}: {status}  ({rep['seconds']} s) -> {pkg}", flush=True)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(prog="aiec", description="model code + config -> verified, tuned attention-decode kernel package")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the tested models' config.json files at pinned revisions (bytesfirst/tested_models.json)")
    f.add_argument("slugs", nargs="*", help="which models (default: all)")
    f.add_argument("--out", default="configs_hub")
    c = sub.add_parser("compile")
    c.add_argument("model", help="config.json path, a folder with config.json, or a Hugging Face id (with --download)")
    c.add_argument("--download", action="store_true", help="allow fetching config.json from the Hugging Face Hub")
    c.add_argument("--revision")
    c.add_argument("--layer", type=int)
    c.add_argument("--no-speed", action="store_true")
    c.add_argument("--explain", action="store_true", help="print every compiler decision (trace, IR, cache candidates, ordering, hoisting, kernel)")
    c.add_argument("--lengths", default="4096,32768")
    c.add_argument("--runs", type=int, default=2)
    c.add_argument("--out", default="packages_auto", help="output folder (under the working directory)")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        from .fetch import fetch
        fetch(a.slugs or None, a.out)
    else:
        compile_cmd(a)


if __name__ == "__main__":
    main()
