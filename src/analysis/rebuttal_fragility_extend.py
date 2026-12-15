"""Extend the anchoring/fragility measurement (run_stage6_mechanism.run_one, unchanged)
to the models the n=9 sweep skipped (OPT, BLOOM, GPT-J, Mistral) and to Gemma-2 with BOS, then recompute
both correlations of the paper on the enlarged set. Mistral and Gemma-2 use BOS and their with-BOS outlier
dims. Any failure is recorded with its exception.
Does NOT touch results/stage6_mechanism_v001.json (its main() overwrites it; only run_one is imported).
Writes results/rebuttal_fragility_extend_v001.json.
"""
import json, os, sys, traceback
import numpy as np, torch
from scipy.stats import spearmanr
import warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("../interventions", "../models", "../data", "../analysis"):
    sys.path.insert(0, os.path.join(HERE, sub))
import intervention as _iv
import run_stage6_mechanism as mech
from build_prompts import load_prompts

R = os.path.join(HERE, "..", "..", "results")
BOS = {"on": False}
_iv.InterventionAdapter._ids = lambda self, text: self.tok(
    text, return_tensors="pt", add_special_tokens=BOS["on"], truncation=True, max_length=self.max_ctx).input_ids.to(self.device)

_orig_load_cfg = mech.load_cfg
BOS_SRC = {"mistral7B": "mistral_bos_remeasure_v001.json", "gemma2_2B": "rebuttal_bos_gemma2_2B_v001.json"}


def load_cfg(tag):
    if tag in BOS_SRC:
        d = json.load(open(os.path.join(R, BOS_SRC[tag])))
        return d["outlier_dims"], mech._formation(d["baseline_sink_rms"]), d.get("width")
    return _orig_load_cfg(tag)
mech.load_cfg = load_cfg


def boot_rho(x, y, n=2000, seed=0):
    x, y = np.asarray(x), np.asarray(y); rng = np.random.default_rng(seed); rs = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i])) > 1 and len(set(y[i])) > 1:
            rs.append(spearmanr(x[i], y[i]).correlation)
    return [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))]


if __name__ == "__main__":
    out_path = os.path.join(R, "rebuttal_fragility_extend_v001.json")
    assert not os.path.exists(out_path), f"{out_path} exists; bump version"
    prompts = load_prompts(["prose"])["prose"][:16]
    new, failures = [], {}
    for tag in ["opt13B", "bloom17B", "gptj6B", "mistral7B", "gemma2_2B"]:
        BOS["on"] = tag in BOS_SRC
        try:
            r = mech.run_one(tag, prompts, "cuda:0", torch.bfloat16)
            r["bos"] = BOS["on"]; new.append(r)
            print(f"  {tag:10s} bos={BOS['on']} anchor={r['norm_anchor']:.3f} base_ppl={r['base_ppl']:.1f} fragility={r['fragility']:.4g}", flush=True)
        except Exception as e:
            failures[tag] = f"{type(e).__name__}: {e}"[:400]
            print(f"  {tag} FAILED: {failures[tag]}", flush=True); traceback.print_exc()
        torch.cuda.empty_cache()
    old = json.load(open(os.path.join(R, "stage6_mechanism_v001.json")))
    rows = {r["tag"]: r for r in old}
    rows.update({r["tag"]: r for r in new})           # with-BOS Gemma-2 replaces the no-BOS row
    census = json.load(open(os.path.join(R, "stage7_mechanism_census_v002.json")))["census_maxR1_j_jplus1"]
    census = {("mistral7B" if k == "mistral7B_withBOS" else k): v for k, v in census.items()}
    g = json.load(open(os.path.join(R, BOS_SRC["gemma2_2B"]))).get("census_maxR1_j_jplus1")
    if g is not None:                                  # with BOS Gemma-2 may gain a post-formation window
        census["gemma2_2B"] = g
    lf = lambda r: float(np.log10(1 + max(r["fragility"], 0)))
    res = {}
    for name, keep in [("all", lambda t, r: True), ("excl_gemma", lambda t, r: t != "gemma2_2B")]:
        ts = [t for t, r in rows.items() if keep(t, r)]
        a = [rows[t]["norm_anchor"] for t in ts]; f = [lf(rows[t]) for t in ts]
        s = spearmanr(a, f)
        res[f"anchor_vs_logfrag_{name}"] = dict(models=ts, n=len(ts), rho=float(s.correlation), p=float(s.pvalue), ci95=boot_rho(a, f))
        tc = [t for t in ts if t in census]
        c = [census[t] for t in tc]; fc = [lf(rows[t]) for t in tc]
        s2 = spearmanr(c, fc)
        res[f"census_vs_logfrag_{name}"] = dict(models=tc, n=len(tc), rho=float(s2.correlation), p=float(s2.pvalue), ci95=boot_rho(c, fc))
    json.dump(dict(_meta=dict(desc=__doc__.strip(), prompts="16 prose, 256 tokens, dose 0 at formation, bf16"),
                   new_rows=new, failures=failures, merged_rows=rows, correlations=res), open(out_path, "w"), indent=1)
    for k, v in res.items():
        print(f"{k:28s} n={v['n']:2d} rho={v['rho']:+.2f} p={v['p']:.3g} CI={v['ci95']}")
    print("saved", out_path)
