"""Per-model abruptness of sink-magnitude formation: for each model with a measurable sink,
the baseline sink-RMS profile m(L) (layer-input index) gives jump layer j = first L with
m(L) >= 0.5*max, and the pre-jump fraction m(j-1)/max. Supports the claim: 'reaches half its maximum
within a single block' with the layer before the jump far below half.
Sources: stage4_ignition_scan_v001.json (core 5), stage6_regen_*_v001.json (new models),
mistral_bos_remeasure_v001.json (Mistral with BOS)."""
import json, os, glob

R = os.path.join(os.path.dirname(__file__), "..", "..", "results")
prof = {}
core = json.load(open(os.path.join(R, "stage4_ignition_scan_v001.json")))
for tag, d in core.items():
    prof[tag] = d["baseline_sink_rms"]
for f in glob.glob(os.path.join(R, "stage6_regen_*_v001.json")):
    tag = os.path.basename(f).replace("stage6_regen_", "").replace("_v001.json", "")
    if tag in ("olmo2_7B", "mistral7B"):   # no sink / superseded no-BOS run
        continue
    prof[tag] = json.load(open(f))["baseline_sink_rms"]
prof["mistral7B"] = json.load(open(os.path.join(R, "mistral_bos_remeasure_v001.json")))["baseline_sink_rms"]

out = {"description": "jump layer j = first layer-input with m(L)>=0.5*max(m); prejump_frac = m(j-1)/max",
       "models": {}}
for tag, m in sorted(prof.items()):
    m = {int(k): v for k, v in m.items()}
    mx = max(m.values())
    js = [L for L in sorted(m) if m[L] >= 0.5 * mx]
    j = js[0]
    pre = m.get(j - 1, 0.0) / mx
    out["models"][tag] = {"jump_layer": j, "max": mx, "prejump_frac": round(pre, 4),
                          "one_block": pre < 0.5}
fracs = [v["prejump_frac"] for v in out["models"].values()]
out["summary"] = {"n_models": len(fracs), "all_one_block": all(v["one_block"] for v in out["models"].values()),
                  "prejump_frac_min": min(fracs), "prejump_frac_max": max(fracs)}
p = os.path.join(R, "abrupt_jump_profile_v001.json")
assert not os.path.exists(p)
json.dump(out, open(p, "w"), indent=1)
print(json.dumps(out["summary"], indent=1))
for t, v in sorted(out["models"].items()):
    print(f"{t:16s} j={v['jump_layer']:3d} prejump={v['prejump_frac']:.3f}")
