"""[local addition] Compile every Triton kernel launch gpu_run.py will make, in a process WITHOUT torch.

Why: on this Windows machine the C: drive is full, so the pagefile cannot grow and free system commit is
~1.8 GB. Importing torch with CUDA takes ~1.2 GB of that, and Triton's in-process LLVM/ptxas then fail with
"Memory allocation failure" on the large latent-attention kernel. Compiling here (torch replaced by a tiny
stub that only answers "which GPU / which stream") fills Triton's on-disk cache; gpu_run.py then loads the
cached cubins instead of compiling.

[option b] The tile search now predicts shared memory and registers itself and searches num_warps/num_stages.
This script:
  1. takes the search's first choice for each (design, input dtype) and the top-5 bf16 speed candidates;
  2. compiles them and checks the real shared memory and spills (ptxas -v) (safety net: if a choice does
     not fit, the next candidate is taken and the event is logged as fallback_fired);
  3. with --validate, compiles every candidate configuration the search ranked and records predicted vs
     real shared memory and registers (prediction error report);
  4. writes tile_fit.json, which gpu_run.py reads so both processes launch exactly the same configurations.

Usage: AIE_GPU_DESC=gpu_desc.json python precompile.py [--validate]
"""
import json, math, os, sys, types, time

# ---- torch stub: Triton's CUDA driver asks torch for the device, capability and stream; nothing else.
if __name__ == "__main__" and "torch" not in sys.modules:  # stub only when run as a script (python -m bytesfirst.precompile)
    _t = types.ModuleType("torch")
    _t.__path__ = []
    _t.version = types.SimpleNamespace(hip=None, cuda="13.0")
    _t.cuda = types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda *a: (8, 6),
                                    current_device=lambda: 0, set_device=lambda *a: None,
                                    current_stream=lambda *a: types.SimpleNamespace(cuda_stream=0))
    _c = types.ModuleType("torch._C")
    _c._cuda_getCurrentRawStream = lambda *a: 0
    _t._C = _c
    sys.modules["torch"], sys.modules["torch._C"] = _t, _c

HERE = os.getcwd()  # inputs/outputs (gpu_desc.json, packages, results) live in the working directory
from triton.runtime.jit import MockTensor
from .byte_compiler import compile_model
from .codegen import (spec_from_plan, search_tiles, emit_triton, Unsupported, _p2, launch_args, predict_resources,
                     TileConfig)
from .models import deepseek_mla, latent_coupled_rope, gqa
import importlib.util
from dataclasses import asdict


class DT:
    def __init__(self, name): self.name = name
    def __str__(self): return "torch." + self.name
    __repr__ = __str__


F32, BF16 = MockTensor(DT("float32")), MockTensor(DT("bfloat16"))
DTYPES = {"fp32": (F32, 4), "bf16": (BF16, 2)}
MODELS = ((deepseek_mla, "deepseek_v3_attention"), (gqa, "llama31_8b_attention"),
          (latent_coupled_rope, "latent_coupled_rope_attention"))


def load(path, name):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return getattr(m, f"{name}_partial"), getattr(m, f"{name}_combine")


def warm(spec, cfg, kern, n, tin):
    """Same arguments as codegen.run_compiled.launch(); returns the compiled partial kernel."""
    P = len(spec.score_parts)
    extra = [] if spec.value_reuses_part is not None else [tin]
    grid, ints, consts, opts = launch_args(spec, cfg, n)
    partial, combine = kern
    k = partial.warmup(*([tin] * P), *([tin] * P), *extra, F32, F32, F32, *ints, float(spec.scale),
                       **consts, **opts, grid=(1,))
    combine.warmup(F32, F32, F32, F32, *([F32] if getattr(spec, "sinks", False) else []), DV=_p2(spec.value_width),
                   SPLITS=cfg.SPLITS, grid=(1,))
    return k


def ptxas_info(k):
    """Registers and spill bytes of a compiled kernel, read from `ptxas -v` on its PTX (no driver needed)."""
    import re, subprocess, tempfile, triton
    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas" + (".exe" if os.name == "nt" else ""))
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "k.ptx")
        open(src, "w").write(k.asm["ptx"])
        r = subprocess.run([ptxas, "-v", f"--gpu-name=sm_{k.metadata.target.arch}", src, "-o", os.path.join(d, "k.o")],
                           capture_output=True, text=True)
    log = r.stdout + r.stderr
    regs = re.search(r"Used (\d+) registers", log)
    spills = re.search(r"(\d+) bytes spill stores", log)
    return int(regs.group(1)) if regs else -1, int(spills.group(1)) if spills else -1


def real(k):
    regs, spills = ptxas_info(k)
    return dict(smem=int(k.metadata.shared), regs=regs, spills=spills)


def compiled_info(spec, cfg, kern, tin):
    return real(warm(spec, cfg, kern, 2048, tin))


SMALL_SPILL = 64  # bytes per thread of register spill tolerated in the autotune list


def first_fitting(spec, cands, kern, tin, limit, log, use):
    for i, c in enumerate(cands):
        r = compiled_info(spec, c, kern, tin)
        # unusable: shared memory over the limit (cannot launch), or spills the model did not predict.
        # Spills the model predicted (> 255 registers: nothing spill-free fits) are a known speed cost, logged.
        if r["smem"] <= limit and (r["spills"] == 0 or c.regs_per_thread > 255):
            if i:
                log.append(dict(use=use, fallback_fired=True, skipped=i, chosen=asdict(c)))
            if r["spills"]:
                log.append(dict(use=use, predicted_spills=True, real=r))
            return c, r
        log.append(dict(use=use, rejected=asdict(c), real=r))
    raise Unsupported("no candidate compiles within this GPU's limits")


def speed_candidates(spec, GPU, cands, kern, tin, LIMIT, log, keep=6):
    """[option c, moved out of main()] The autotune list (see RUN_NOTES 16): returns [(TileConfig, real)]."""
    out = []
    # autotune list: the first 6 distinct resource configurations in predicted order that compile
    # without (more than a few bytes of) spilling, each at its predicted-best SPLITS and at the first SPLITS giving >= 4 programs
    # per SM (the model ranks SPLITS nearly equal; few programs per SM cannot hide latency).
    # A predicted spill within the register model's measured error (15% over 255) is compiled and
    # judged by ptxas; beyond that it is not tried. Only usable configurations count toward the 6.
    # Usable: real shared memory within the limit and at most SMALL_SPILL bytes of spill.
    order = sorted(cands, key=lambda c: (round(c.est_us, 3), -c.num_stages, abs(c.num_warps - 4), -c.BLOCK_N, -c.HB))
    groups = {}
    for c2 in order:
        groups.setdefault((c2.HB, c2.BLOCK_N, c2.num_warps, c2.num_stages, c2.BLOCK_D), []).append(c2)
    kept = 0
    for key, cs in groups.items():
        if kept == keep:
            break
        if cs[0].regs_per_thread > 255 * 1.15:
            continue
        try:
            r2 = compiled_info(spec, cs[0], kern, tin)
        except Exception as e:  # e.g. ptxas out of host memory
            log.append(dict(use="speed", compile_failed=asdict(cs[0]), error=str(e)[:200]))
            continue
        # a few bytes of spill are only a small speed cost, which the autotune then measures (phase 1's
        # best DeepSeek tile spills 8 bytes and is 24% faster than the best spill-free one); more is dropped
        if r2["smem"] > LIMIT or r2["spills"] > SMALL_SPILL:
            what = "dropped_predicted_spill" if cs[0].regs_per_thread > 255 and r2["smem"] <= LIMIT else "fallback_fired"
            log.append({"use": "speed", what: asdict(cs[0]), "real": r2})
            continue
        if cs[0].regs_per_thread > 255 or r2["spills"]:
            log.append(dict(use="speed", kept_small_or_no_spill=asdict(cs[0]), real=r2))
        kept += 1
        pick = [cs[0]]
        many = [c3 for c3 in cs if math.prod(launch_args(spec, c3, 32768)[0]) >= 4 * GPU["sms"]]
        if many and many[0] is not cs[0]:
            pick.append(many[0])
        for c2 in pick:
            out.append((c2, r2))  # SPLITS does not change resources
    return out


def main(validate=False):
    GPU = json.load(open(os.environ.get("AIE_GPU_DESC", os.path.join(HERE, "gpu_desc.json"))))
    LIMIT = GPU["smem_per_sm"]
    out, done = {}, 0
    for mkm, slug in MODELS:
        model = mkm()
        plan = compile_model(model, 32768)[0]
        try:
            spec = spec_from_plan(model, plan)
        except Unsupported as e:
            print(slug, "unsupported:", e); continue
        pkg = os.path.join(HERE, "packages_gpu", slug); os.makedirs(pkg, exist_ok=True)
        kpath = os.path.join(pkg, f"{slug}.py"); open(kpath, "w").write(emit_triton(spec, slug))
        kern = load(kpath, slug)
        rec = dict(shape=spec.shape, check={}, speed=[], log=[], validation=[])
        for dname, (tin, elem) in DTYPES.items():
            if validate:
                # every distinct resource configuration the search ranks (SPLITS does not change resources)
                seen = set()
                _, allc = search_tiles(spec, GPU, 32768, elem=elem, limit=None, check_fit=False)
                for c3 in allc:
                    key = (c3.HB, c3.BLOCK_N, c3.num_warps, c3.num_stages, c3.BLOCK_D)
                    if key in seen or c3.smem_bytes > 2 * LIMIT or c3.regs_per_thread > 510:
                        continue  # band around the fit boundary: up to 2x the limits
                    seen.add(key)
                    try:
                        r3 = compiled_info(spec, c3, kern, tin)
                    except Exception as e:
                        r3 = dict(error=f"{type(e).__name__}: {str(e)[:120]}")
                    rec["validation"].append(dict(dtype=dname, HB=c3.HB, BLOCK_N=c3.BLOCK_N, num_warps=c3.num_warps,
                                                  num_stages=c3.num_stages, BLOCK_D=c3.BLOCK_D,
                                                  pred_smem=c3.smem_bytes, pred_regs=c3.regs_per_thread, **r3))
                print(slug, dname, "validated", len(seen), flush=True)
                json.dump(out | {slug: rec}, open(os.path.join(HERE, "tile_validation_partial.json"), "w"), indent=1)
                continue
            best, cands = search_tiles(spec, GPU, 32768, elem=elem, limit=None)
            c, r = first_fitting(spec, cands, kern, tin, LIMIT, rec["log"], f"check_{dname}")
            rec["check"][dname] = dict(asdict(c), real=r)
            print(slug, "check", dname, asdict(c), r, flush=True)
            if dname == "bf16":
                rec["predicted_best_bf16"] = asdict(best)
                rec["speed"] = [dict(asdict(c2), real=r2) for c2, r2 in
                                speed_candidates(spec, GPU, cands, kern, tin, LIMIT, rec["log"])]
        if not validate:
            # compile every launch gpu_run.py makes (ints specialise on n and split_len)
            for dname, (tin, elem) in DTYPES.items():
                for n in (200, 2048):
                    warm(spec, TileConfig(**{k: v for k, v in rec["check"][dname].items() if k != "real"}), kern, n, tin); done += 1
            for c in rec["speed"]:
                for n in (4096, 32768, 16384, 8192):
                    warm(spec, TileConfig(**{k: v for k, v in c.items() if k != "real"}), kern, n, BF16); done += 1
        out[slug] = rec
    name = "tile_validation.json" if validate else "tile_fit.json"
    json.dump(out, open(os.path.join(HERE, name), "w"), indent=1)
    print("compiled launches", done, "->", name)


if __name__ == "__main__":
    main(validate="--validate" in sys.argv)
