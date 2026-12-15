"""One table from results/rebuttal_partial_ablation_<tag>_v001.json.
Per model, max over l in {j, j+1} of the compensation kappa at each dose (and content-mean replacement),
plus at full ablation the direction (cos_O at the l of max kappa), downstream sink attention (attn_down),
and perplexity at the mildest dose. Writes results/rebuttal_E1_summary_v001.json."""
import glob, json, os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
CONDS = ["dose=0.75", "dose=0.5", "dose=0.25", "dose=0.1", "dose=0.0", "mean"]
rows = {}
for f in sorted(glob.glob(os.path.join(R, "rebuttal_partial_ablation_*_v001.json"))):
    d = json.load(open(f)); m, s = d["_meta"], d["summary"]; j = m["jump_j"]
    tag = os.path.basename(f)[len("rebuttal_partial_ablation_"):-len("_v001.json")]
    g = lambda l, c, k: s[f"l={l}|{c}"][k]["mean"]
    kap = {c: max(g(j, c, "kappa"), g(j + 1, c, "kappa")) for c in CONDS}
    lbest = max((j, j + 1), key=lambda l: g(l, "dose=0.0", "kappa"))
    rows[tag] = dict(norm=m["norm"], j=j, kappa_max=kap,
                     kappa_ci_dose075=[s[f"l={l}|dose=0.75"]["kappa"]["ci95"] for l in (j, j + 1)],
                     rho_dose0={l: g(l, "dose=0.0", "rho") for l in (j, j + 1)},
                     cosO_dose0_at_best=g(lbest, "dose=0.0", "cos_O"),
                     attn_down_dose0_at_j=g(j, "dose=0.0", "attn_down"),
                     ppl_frac_dose075={l: g(l, "dose=0.75", "ppl_frac") for l in (j, j + 1)})
json.dump(dict(_meta=dict(desc=__doc__.strip()), per_model=rows), open(os.path.join(R, "rebuttal_E1_summary_v001.json"), "w"), indent=1)

print(f"{'model':12s} norm  " + " ".join(f"{c[5:] if c.startswith('dose') else c:>6s}" for c in CONDS) + "   cosO0  attD0  ppl@.75(j)")
for norm in ("LN", "LN-nonparam", "RMS"):
    for t, r in rows.items():
        if r["norm"] == norm:
            print(f"{t:12s} {norm[:4]:4s}  " + " ".join(f"{r['kappa_max'][c]:6.3f}" for c in CONDS)
                  + f"   {r['cosO_dose0_at_best']:5.3f}  {r['attn_down_dose0_at_j']:5.3f}  {r['ppl_frac_dose075'][r['j']]:+.3f}")
for norm in ("LN", "RMS"):
    v = [r["kappa_max"]["dose=0.75"] for r in rows.values() if r["norm"] == norm]
    if v:
        print(f"{norm} kappa@0.75 range: {min(v):.3f}..{max(v):.3f}")
