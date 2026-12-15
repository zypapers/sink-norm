"""Does the formed-sink ratio R_f of Phi-2 and OLMo-1-1B depend on the prompts whose attention sink is NOT position 0?

The sink bridge (results/camera_sink_bridge_<tag>_v001.json) finds the most-attended token at a later position on 8 of
24 prompts in Phi-2 and 6 of 24 in OLMo-1-1B. The restoration probe acts on position 0. This script reruns the probe
of the paper (diag_ignition_scan.scan_model: InterventionAdapter, same outlier dims and origin as the saved run, same
24 prose prompts, bf16, ablate-once at L, read L+1) at L = j and j+1, keeping per-prompt values, and reports
  - the paper estimator R1(L) = mean_p ablated_p(L+1) / mean_p baseline_p(L+1) on all prompts (must reproduce the
    saved R1_by_layer), and on the two prompt groups separately;
  - per-prompt ratios ablated_p / baseline_p.
Prompts are matched to the bridge rows by index (both use load_prompts(["prose"])["prose"][:24], no special tokens,
max 256 tokens).

Usage: python3 src/analysis/camera_perprompt_rf.py --tag phi2 [--device cuda]
Writes results/camera_perprompt_rf_<tag>_v001.json (never overwrites).
"""
import argparse, json, os, sys, time
import numpy as np, torch
import warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("../interventions", "../data", "../models"):
    sys.path.insert(0, os.path.join(HERE, sub))
from intervention import InterventionAdapter
from build_prompts import load_prompts
from run_stage4_pathB import MAX_TOKENS

R = os.path.join(HERE, "..", "..", "results")
CFG = {  # tag: (hf name, adapter family, saved run with dims/origin/R1, jump layer j as in the ledger)
    "phi2": ("microsoft/phi-2", "phi", "stage6_regen_phi2_v001.json", 3),
    "olmo1B": ("allenai/OLMo-1B-hf", "olmo", "rebuttal_olmo_regen_olmo1B_v001.json", 2),
}


def rms(res, L, dims):
    return float(np.sqrt(np.mean(res[L][0, dims] ** 2)))


def est(abl, base, idx):
    return float(np.mean([abl[i] for i in idx]) / np.mean([base[i] for i in idx])) if idx else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out_path = os.path.join(R, f"camera_perprompt_rf_{a.tag}_v001.json")
    assert not os.path.exists(out_path), f"refusing to overwrite {out_path}"
    name, fam, saved_f, j = CFG[a.tag]
    saved = json.load(open(os.path.join(R, saved_f)))
    dims, origin = saved["outlier_dims"], saved["ME_layer"]
    bridge = json.load(open(os.path.join(R, f"camera_sink_bridge_{a.tag}_v001.json")))["rows"]
    prompts = load_prompts(["prose"])["prose"][:24]
    assert len(bridge) == len(prompts) == 24
    t0 = time.time()
    ad = InterventionAdapter(name, fam, dims, origin, device=a.device, dtype=torch.bfloat16)
    ad.max_ctx = min(ad.max_ctx, MAX_TOKENS)
    layers = [j, j + 1]
    ad.set_dose(1.0)
    base = {L: [] for L in range(j, j + 3)}
    ntok = []
    for p in prompts:
        res, ids = ad.residuals(p)
        ntok.append(len(ids))
        for L in base:
            base[L].append(rms(res, L, dims))
    abl = {}
    for L in layers:
        ad.set_dose(0.0); ad.set_ablate_once_at(L)
        abl[L] = []
        for p in prompts:
            res, _ = ad.residuals(p)
            abl[L].append(rms(res, L + 1, dims))
    ad.close()
    assert [r["n"] for r in bridge] == ntok, "bridge and probe tokenized the prompts differently"
    sink0 = [i for i, r in enumerate(bridge) if r["attn_tok"] == 0]
    later = [i for i, r in enumerate(bridge) if r["attn_tok"] != 0]
    allp = list(range(24))
    out = dict(_meta=dict(desc=__doc__.split("\n")[0], model=name, tag=a.tag, j=j, dims=dims, origin=origin,
                          saved_run=f"results/{saved_f}", n_prompts=24, max_tokens=MAX_TOKENS, dtype="bf16",
                          script="src/analysis/camera_perprompt_rf.py", runtime_s=round(time.time() - t0, 1)),
               groups=dict(sink_at_0=sink0, sink_later=later,
                           sink_later_positions=[bridge[i]["attn_tok"] for i in later]),
               per_prompt={str(L): dict(baseline_in=base[L], baseline_out=base[L + 1], ablated_out=abl[L],
                                        ratio=[abl[L][i] / base[L + 1][i] for i in allp]) for L in layers},
               R1={}, saved_R1={str(L): saved["R1_by_layer"][str(L)] for L in layers})
    for L in layers:
        out["R1"][str(L)] = dict(all=est(abl[L], base[L + 1], allp), sink_at_0=est(abl[L], base[L + 1], sink0),
                                 sink_later=est(abl[L], base[L + 1], later))
    out["R_f"] = {g: max(out["R1"][str(L)][g] for L in layers) for g in ("all", "sink_at_0", "sink_later")}
    out["R_f_saved"] = max(out["saved_R1"].values())
    json.dump(out, open(out_path, "w"), indent=1)
    print(a.tag, "R_f all %.4f (saved %.4f) | sink at 0 (n=%d) %.4f | sink later (n=%d) %.4f" % (
        out["R_f"]["all"], out["R_f_saved"], len(sink0), out["R_f"]["sink_at_0"], len(later), out["R_f"]["sink_later"]))
    for L in layers:
        print("  L=%d" % L, {k: round(v, 4) for k, v in out["R1"][str(L)].items()}, "saved %.4f" % out["saved_R1"][str(L)])
        print("    baseline_in (sink at L) at-0 mean %.1f | later mean %.1f" % (
            np.mean([base[L][i] for i in sink0]), np.mean([base[L][i] for i in later]) if later else float("nan")))
    print("  wrote", out_path, "%.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
