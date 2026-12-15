"""Fill summary: the values of the paper's numbers from the scripts/camera_runs.sh runs, computed from saved results only.

Reads
  results/camera_sink_bridge_<tag>_v001.json   (16 models; OLMo-2 has no sink)
  results/camera_cutoff_sweep_<tag>_v001.json  (5 core models)
  results/camera_kinetic_proxy_<tag>_v001.json (5 core models)
Writes results/camera_fill_summary_v001.json (refuses to overwrite). Run after scripts/camera_runs.sh.
"""
import json, os, sys

R = os.path.join(os.path.dirname(__file__), "..", "..", "results")
OUT = os.path.join(R, "camera_fill_summary_v001.json")
SINK = ["gpt2medium", "gptneo13B", "opt13B", "bloom17B", "gptj6B", "pythia14b", "falcon7B", "phi2", "olmo1B",
        "olmo7B", "Llama321B", "Llama318B", "mistral7B", "Qwen38B", "gemma2_2B"]
NOSINK = ["olmo2_7B"]
CORE = ["gpt2medium", "pythia14b", "Llama321B", "Llama318B", "Qwen38B"]
TAUS = ["20", "25", "30", "35", "40", "45"]
VIEWS = ["raw", "proj_k2", "proj_k4"]


def load(kind, t):
    p = os.path.join(R, f"camera_{kind}_{t}_v001.json")
    if not os.path.exists(p):
        sys.exit(f"missing {p}: run scripts/camera_runs.sh first")
    return json.load(open(p))


def main():
    if os.path.exists(OUT):
        sys.exit(f"refusing to overwrite {OUT}")
    out = {"_meta": {"script": "src/analysis/camera_fill_summary.py",
                     "sources": ["results/camera_sink_bridge_*_v001.json", "results/camera_cutoff_sweep_*_v001.json",
                                 "results/camera_kinetic_proxy_*_v001.json"]}}

    # 1. sink bridge (Setup, "The massive activation marks the attention sink")
    br = {t: load("sink_bridge", t) for t in SINK + NOSINK}
    keys = ["mass_tok0_frac", "attn_tok0_frac", "mass_eq_attn_frac", "mass_ratio_med", "attn_ratio_med", "n_prompts"]
    out["bridge_per_model"] = {t: {k: br[t][k] for k in keys} for t in br}
    s = [br[t] for t in SINK]
    out["bridge_sink_models"] = {
        "n_models": len(SINK),
        "min_mass_eq_attn_frac": min(b["mass_eq_attn_frac"] for b in s),
        "min_mass_tok0_frac": min(b["mass_tok0_frac"] for b in s),
        "min_attn_tok0_frac": min(b["attn_tok0_frac"] for b in s),
        "models_below_1_any": sorted(t for t in SINK if min(br[t]["mass_eq_attn_frac"], br[t]["mass_tok0_frac"],
                                                             br[t]["attn_tok0_frac"]) < 1.0),
        "mass_ratio_med_min": min(b["mass_ratio_med"] for b in s),
        "mass_ratio_med_max": max(b["mass_ratio_med"] for b in s),
        "argmin_mass_ratio": min(SINK, key=lambda t: br[t]["mass_ratio_med"]),
        "argmax_mass_ratio": max(SINK, key=lambda t: br[t]["mass_ratio_med"]),
    }
    out["bridge_olmo2"] = {k: br["olmo2_7B"][k] for k in keys}

    # 2. cutoff sweep (Section 4, "Clustering")
    cs = {t: load("cutoff_sweep", t) for t in CORE}
    grid = {}
    for v in VIEWS:
        grid[v] = {}
        for tau in TAUS:
            nm = [t for t in CORE if cs[t]["verdict"][v][tau]["interior_peak_above_both_endpoints"]]
            netdown = [t for t in CORE if cs[t]["verdict"][v][tau]["net"] < 0]
            grid[v][tau] = {"n_nonmonotone": len(nm), "nonmonotone_models": nm,
                            "n_net_decrease": len(netdown), "net_decrease_models": netdown}
    out["cutoff_grid"] = grid
    out["cutoff_tau30_reproduces_stage2"] = {
        t: {v: cs[t]["tau30_reproduces_stage2"][v]["max_abs_diff_vs_stage2"] for v in VIEWS} for t in CORE}
    out["cutoff_outliers_match_stage2"] = {
        t: cs[t]["_meta"]["outlier_dims"] == cs[t]["_meta"]["stage2_outlier_dims"] for t in CORE}

    # 3. kinetic proxy (Section 4, "Kinetic lost-in-the-middle")
    kp = {t: load("kinetic_proxy", t) for t in CORE}
    C = {t: kp[t]["bound_C_univ"] for t in CORE}
    assert len(set(round(c, 12) for c in C.values())) == 1, C
    c = next(iter(C.values()))
    lg = {t: [v["log10_sup_a_n"] for v in kp[t]["per_layer"].values()] for t in CORE}   # log space: Pythia's
    sup_min = 10 ** min(min(v) for v in lg.values())                                      # e^beta overflows a float
    out["kinetic"] = {
        "per_model": {t: {"beta_min": kp[t]["beta_eff"]["min"], "beta_median": kp[t]["beta_eff"]["median"],
                          "beta_max": kp[t]["beta_eff"]["max"], "log10_sup_a_n_min": min(lg[t]),
                          "log10_sup_a_n_max": max(lg[t])} for t in CORE},
        "beta_eff_min": min(kp[t]["beta_eff"]["min"] for t in CORE),
        "beta_eff_max": max(kp[t]["beta_eff"]["max"] for t in CORE),
        "argmax_beta_eff_max": max(CORE, key=lambda t: kp[t]["beta_eff"]["max"]),
        "sup_a_n_min": sup_min,
        "bound_C_univ_3_minus_sqrt3": c,
        "t_max": c / sup_min,
        "note": "condition t*sup_n a_n <= min{3-sqrt3, 2(1-e^-lambda)} <= 3-sqrt3, so t <= (3-sqrt3)/min sup_n a_n",
    }
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ["bridge_sink_models", "bridge_olmo2"]}, indent=1))
    for v in VIEWS:
        print(v, {tau: (g["n_nonmonotone"], g["n_net_decrease"]) for tau, g in grid[v].items()})
    print(json.dumps({k: v for k, v in out["kinetic"].items() if k != "per_model"}, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
