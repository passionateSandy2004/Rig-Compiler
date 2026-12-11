"""[option c] Measure the occupancy terms of the time model (codegen.search_tiles) from autotune timings.

Data: every autotune list timed on this GPU — each list is up to 12 tile configurations of one kernel at one
context length, each with the model's predicted time and the measured time.
  fit set : the hand-described designs (gpu_results*.json, option-b runs 2-4)
  test set: the automatically compiled models (packages_auto/*/report.json) — shapes the fit never saw.
Grid search over gpu["occ_warps_mem"], ["occ_warps_tc"], ["wave_s"] minimising the mean log regret on the fit set
(regret = measured time of the model's pick / measured time of the list's winner), ties -> lower median |log error|.
Writes occupancy_fit.json, and the chosen constants into gpu_desc.json (only with --write).
"""
import glob, itertools, json, math, os, statistics, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root: configs_hub/, packages_hub_speed/, gpu_desc.json, results
os.makedirs(os.path.join(HERE, ".tmp"), exist_ok=True)
from bytesfirst.byte_compiler import compile_model
from bytesfirst.codegen import spec_from_plan, search_tiles
from bytesfirst import models as models
KEYS = ("HB", "BLOCK_N", "SPLITS", "num_warps", "num_stages", "BLOCK_D")
GPU0 = {k: v for k, v in json.load(open(os.path.join(HERE, "gpu_desc.json"))).items()
        if k not in ("occ_warps_mem", "occ_warps_tc", "wave_s")}
HAND = {"DeepSeek-V3-style latent attention (decoupled RoPE)": models.deepseek_mla,
        "Llama-3.1-8B-style grouped-query attention": models.gqa,
        "Latent attention with coupled RoPE": models.latent_coupled_rope}


def key(d):
    return tuple(int(d.get(k) or 0) for k in KEYS)


def lists():
    """[(set, design, spec, n, [(key, measured_us)])]"""
    out, specs = [], {}
    for f in ["gpu_results_b_run2.json", "gpu_results_b_run3.json", "gpu_results.json"]:
        for m in json.load(open(os.path.join(HERE, f)))["models"]:
            if m["model"] not in specs:
                mod = HAND[m["model"]]()
                specs[m["model"]] = spec_from_plan(mod, compile_model(mod, 32768)[0])
            for n, sp in m["speed"].items():
                at = [(key(a), a["measured_us"]) for a in sp.get("autotune", []) if a.get("measured_us")]
                if at:
                    out.append(("fit", m["model"] + f" [{f}]", specs[m["model"]], int(n.split("_")[0]), at))
    from bytesfirst import trace_frontend as tf
    for rp in sorted(glob.glob(os.path.join(HERE, "packages_auto", "*", "report.json"))):
        rep = json.load(open(rp))
        sp = rep.get("steps", {}).get("speed")
        if not sp:
            continue
        cfg, meta = tf.load_config(rep["model"])
        attn, rot, _ = tf.build_module(cfg, rep["layer"])
        ir = tf.build_ir(tf.trace_structure(attn, rot), rep["slug"])
        spec = spec_from_plan(ir.model, compile_model(ir.model, 32768)[0])
        for n, d in sp.items():
            for i, run in enumerate(d["autotune"]):
                at = [(key(a), a["measured_us"]) for a in run if a.get("measured_us")]
                if at:
                    out.append(("test", f"{rep['slug']} run{i + 1}", spec, int(n), at))
    return out


def score(L, params, cache):
    gpu = dict(GPU0, **{k: v for k, v in params.items() if v})
    res = []
    for st, name, spec, n, at in L:
        ck = (id(spec), n, tuple(sorted(params.items())))
        if ck not in cache:
            _, cands = search_tiles(spec, gpu, n, elem=2, limit=None, check_fit=False)
            cache[ck] = {key(c.__dict__): c.est_us for c in cands}
        est = cache[ck]
        known = [(k, m) for k, m in at if k in est]
        if not known:
            continue
        pick = min(known, key=lambda km: est[km[0]])
        best = min(known, key=lambda km: km[1])
        res.append(dict(set=st, name=name, n=n, agree=pick[0] == best[0], regret=pick[1] / best[1],
                        log_err=statistics.median(abs(math.log(est[k] / m)) for k, m in known)))
    return res


def summarise(res, st):
    r = [x for x in res if x["set"] == st]
    return dict(lists=len(r), first_choice_is_winner=sum(x["agree"] for x in r),
                mean_regret=round(math.exp(statistics.mean(math.log(x["regret"]) for x in r)), 3),
                worst_regret=round(max(x["regret"] for x in r), 3),
                median_abs_log_error=round(statistics.median(x["log_err"] for x in r), 3))


if __name__ == "__main__":
    L = lists()
    print("lists:", sum(1 for x in L if x[0] == "fit"), "fit,", sum(1 for x in L if x[0] == "test"), "test", flush=True)
    cache = {}
    before = score(L, {}, cache)
    grid = []
    for wm, wt, ws in itertools.product((None, 4, 8, 12, 16, 24, 32), (None, 4, 8, 12, 16, 24, 32),
                                        (0, 2e-6, 5e-6, 10e-6, 20e-6, 40e-6)):
        p = dict(occ_warps_mem=wm, occ_warps_tc=wt, wave_s=ws)
        s = summarise(score(L, p, cache), "fit")
        grid.append((math.log(s["mean_regret"]), s["median_abs_log_error"], p, s))
    grid.sort(key=lambda g: (round(g[0], 4), g[1]))
    best = grid[0][2]
    after = score(L, best, cache)
    out = dict(params=best, before={st: summarise(before, st) for st in ("fit", "test")},
               after={st: summarise(after, st) for st in ("fit", "test")},
               per_list=[dict(b, after_agree=a["agree"], after_regret=round(a["regret"], 3), regret=round(b["regret"], 3))
                         for b, a in zip(before, after)],
               top5=[dict(params=g[2], fit=g[3]) for g in grid[:5]])
    json.dump(out, open(os.path.join(HERE, "occupancy_fit.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("params", "before", "after")}, indent=1))
    if "--write" in sys.argv:
        d = json.load(open(os.path.join(HERE, "gpu_desc.json")))
        d.update({k: v for k, v in best.items() if v})
        d["occupancy_note"] = "occ_warps_mem / occ_warps_tc / wave_s fitted by occupancy_fit.py on measured autotune lists"
        json.dump(d, open(os.path.join(HERE, "gpu_desc.json"), "w"), indent=1)
        print("written to gpu_desc.json")
