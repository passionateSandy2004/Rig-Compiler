"""Download each tested model's config.json (only that file) at its pinned revision, listed in tested_models.json (next to this file).
No weights, no code, no token. Writes configs_hub/<slug>.json in the working directory."""
import json, os

LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tested_models.json")


def fetch(slugs=None, out="configs_hub", list_path=None):
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from huggingface_hub import hf_hub_download
    models = json.load(open(list_path or LIST))["models"]
    os.makedirs(out, exist_ok=True)
    done = {}
    for slug, m in models.items():
        if slugs and slug not in slugs:
            continue
        path = hf_hub_download(m["repo"], "config.json", revision=m["revision"], token=False)
        d = json.load(open(path))
        d["_aiec_source"] = f"huggingface.co/{m['repo']} config.json @ {m['revision']}" + (f" ({m['note']})" if m.get("note") else "")
        d["_aiec_layer"] = m.get("layer", 0)
        dst = os.path.join(out, f"{slug}.json")
        json.dump(d, open(dst, "w"), indent=1)
        done[slug] = dst
        print(f"{slug}: {m['repo']} @ {m['revision'][:8]} -> {dst}", flush=True)
    return done
