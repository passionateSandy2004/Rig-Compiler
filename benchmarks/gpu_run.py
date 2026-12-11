"""Hand-written attention designs (models.py) through the compiler on this GPU; see the gpu module for the steps.
Run from the repository root: python benchmarks/gpu_run.py  (writes gpu_results.json, packages_gpu/)."""
from bytesfirst.gpu import *  # noqa: F401,F403  (GPU description, helpers)
from bytesfirst.gpu import gc, copy
import os, json, math, statistics
import numpy as np
import torch
from bytesfirst.byte_compiler import compile_model
from bytesfirst.codegen import (spec_from_plan, search_tiles, emit_triton, run_compiled, Unsupported, _p2, TileConfig,
                                launch_args, cache_slices)
from bytesfirst.models import deepseek_mla, latent_coupled_rope, gqa
from bytesfirst.refcheck import Env, reference
HERE = os.getcwd()
_fit = os.environ.get('AIE_TILE_FIT', os.path.join(HERE, 'tile_fit.json'))
TILE_FIT = json.load(open(_fit)) if os.path.exists(_fit) else None

results = dict(gpu=GPU, models=[])
for mkm, slug in ((deepseek_mla, "deepseek_v3_attention"), (gqa, "llama31_8b_attention"),
                  (latent_coupled_rope, "latent_coupled_rope_attention")):
    model = mkm()
    rec = dict(model=model.name)
    plan = compile_model(model, 32768)[0]
    try:
        spec = spec_from_plan(model, plan)
    except Unsupported as e:
        rec["status"] = str(e); results["models"].append(rec); continue
    pkg = os.path.join(HERE, "packages_gpu", slug); os.makedirs(pkg, exist_ok=True)
    kpath = os.path.join(pkg, f"{slug}.py"); open(kpath, "w").write(emit_triton(spec, slug))
    kern = load(kpath, slug)
    # [option b] configurations come from tile_fit.json (written by precompile.py from the same search, after
    # compiling them): the search's first choice per input dtype, unless the safety net had to skip it, and the
    # top-5 bf16 candidates for autotuning. Without the file, the search's own choices are used directly.
    best, top = search_tiles(spec, GPU, 32768, elem=2)
    check_cfg = {"fp32": search_tiles(spec, GPU, 32768, elem=4)[0], "bf16": best}
    if TILE_FIT is not None and slug in TILE_FIT:
        fr = TILE_FIT[slug]
        mkc = lambda d: TileConfig(**{k: v for k, v in d.items() if k != "real"})
        check_cfg = {t: mkc(d) for t, d in fr["check"].items()}
        top = [mkc(d) for d in fr["speed"]]
        best = mkc(fr["predicted_best_bf16"])
        rec["tiles"] = dict(check={t: dict(HB=d["HB"], BLOCK_N=d["BLOCK_N"], SPLITS=d["SPLITS"], num_warps=d["num_warps"],
                                         num_stages=d["num_stages"], BLOCK_D=d["BLOCK_D"], pred_smem=d["smem_bytes"],
                                         real_smem=d["real"]["smem"], pred_regs=d["regs_per_thread"],
                                         real_regs=d["real"]["regs"]) for t, d in fr["check"].items()},
                            fallback_fired=[x for x in fr["log"] if x.get("fallback_fired")], smem_limit=GPU["smem_per_sm"])
    rec["kernel_shape"] = spec.shape
    rec["sharing"] = dict(score_parts=[dict(cache=b, width=w, heads_per_slice=sh) for (b, w), sh in zip(spec.score_parts, spec.part_share)],
                          value=dict(cache=spec.value_cache, width=spec.value_width, heads_per_slice=spec.value_share,
                                     reuses_score_tile=spec.value_reuses_part is not None))
    # correctness, fp32 and bf16
    checks = {}
    for n in (200, 2048):
        env = Env(model, n)
        ref = reference(model, env)
        trim_env(model, plan, spec, env)
        for dname, mi in (("fp32", f32_make), ("bf16", bf16_make)):
            got = run_compiled(model, plan, spec, check_cfg[dname], env, kern, n, make=f32_make, get=getter, make_in=mi,
                               make_stack=stack_on_device(torch.float32 if dname == "fp32" else torch.bfloat16))
            checks[f"{dname}_{n}"] = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
            del got; gc.collect(); torch.cuda.empty_cache()  # [local change] free device inputs between checks
        del env, ref; gc.collect()
    rec["rel_error"] = checks
    rec["correct"] = all(v < (2e-2 if k.startswith("bf16") else 5e-3) for k, v in checks.items())
    # autotune + speed
    speed = {}
    for n_req in (4096, 32768):
        # [local change] if a context length does not fit this 4 GB / commit-limited machine, halve it and
        # record both the requested and the measured length (never silently).
        n = n_req
        while True:
            try:
                speed_n = speed_at(model, plan, spec, best, top, kern, n)
                break
            except (torch.OutOfMemoryError, MemoryError, RuntimeError) as e:
                if "out of memory" not in str(e).lower() and not isinstance(e, (torch.OutOfMemoryError, MemoryError)):
                    raise
                print(f"  OOM at n={n}: {type(e).__name__}; retrying at n={n // 2}")
                torch.cuda.empty_cache()
                if n // 2 < 2048:
                    speed_n = dict(error=f"out of memory down to n={n}")
                    break
                n //= 2
        if n != n_req:
            speed_n["note"] = f"requested n={n_req}; out of GPU/system memory, measured at n={n}"
        speed[n if n not in speed else f"{n}_requested_{n_req}"] = speed_n  # never overwrite an earlier length
        torch.cuda.empty_cache()
    rec["speed"] = speed
    results["models"].append(rec)
    print(json.dumps(rec, indent=1))
json.dump(results, open(os.path.join(HERE, "gpu_results.json"), "w"), indent=1)
print("wrote gpu_results.json")
