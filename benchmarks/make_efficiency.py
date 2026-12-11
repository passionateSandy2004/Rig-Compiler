"""EFFICIENCY.md from packages_hub_speed/*/report.json (all six models on the downloaded, pinned configs).
Per model and context: time per decode step (one layer's attention), speed-ups, KV-cache memory per token vs the
library's own cache, and memory bandwidth achieved vs this GPU's measured copy bandwidth."""
import glob, json, os
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root: configs_hub/, packages_hub_speed/, gpu_desc.json, results
os.makedirs(os.path.join(HERE, ".tmp"), exist_ok=True)
PEAK = json.load(open(os.path.join(HERE, "gpu_desc.json")))["hbm_bw"] / 1e9
L = []
w = L.append
w("# Efficiency on the official configs (RTX 3050 Laptop, bf16, one layer's attention per new token)\n")
w(f"Bandwidth % is against this GPU's measured copy bandwidth ({PEAK:.0f} GB/s): decode attention is limited by memory, "
  "so this is how close the kernel gets to the hardware limit.\n")
w("| model | context | ours µs (2 runs) | naive µs | library attention µs | × naive | × library | cache per token: ours / library | memory saved | ours GB/s | % of peak |")
w("|---|---|---|---|---|---|---|---|---|---|---|")
rows = []
for p in sorted(glob.glob(os.path.join(HERE, "packages_hub_speed", "*", "report.json"))):
    r = json.load(open(p))
    for n, d in (r["steps"].get("speed") or {}).items():
        n_i = int(n)
        ours_b = r["steps"]["plan"]["cache_bytes_per_token_bf16"]
        lib_b = d["library_cache_MB"] * 1e6 / n_i
        gbs = d["kernel_MB_read"] * 1e6 / (d["generated_us_median"] * 1e-6) / 1e9
        note = f" ({d['note'].split(';')[0]})" if d.get("note") else ""
        w(f"| {r['slug']} | {n_i}{note} | {d['generated_us_median']} ({', '.join(str(round(x, 1)) for x in d['generated_us_runs'])}) | "
          f"{d['naive_us_median']} | {d['library_core_us_median']} | {d['speedup_vs_naive']}× | {d['speedup_vs_library_core']}× | "
          f"{ours_b} B / {lib_b:.0f} B | {lib_b / ours_b:.1f}× | {gbs:.0f} | {100 * gbs / PEAK:.0f}% |")
        rows.append((r["slug"], n_i, d, ours_b, lib_b, gbs))
w("\nnaive = plain attention over K/V expanded to every head; library = the transformers module's own attention "
  "function on its own cache (SDPA, or eager for Gemma2 / gpt-oss, whose soft-capping / sinks SDPA cannot do). "
  "Cache per token = bytes stored per token per layer (bf16).\n")
open(os.path.join(HERE, "EFFICIENCY.md"), "w", encoding="utf-8").write("\n".join(L))
json.dump([dict(model=s, n=n, ours_us=d["generated_us_median"], naive_us=d["naive_us_median"],
                library_us=d["library_core_us_median"], x_naive=d["speedup_vs_naive"], x_library=d["speedup_vs_library_core"],
                cache_B_per_token=o, library_cache_B_per_token=round(l), GBps=round(g), pct_peak=round(100 * g / PEAK))
           for s, n, d, o, l, g in rows], open(os.path.join(HERE, "efficiency.json"), "w"), indent=1)
print("written EFFICIENCY.md")
