"""Decompose each restoration-width run by
position relative to the jump layer j, using only saved R1 profiles (CPU, no forward passes).

R1(l) ablates the sink at hidden state l and measures h_{l+1}, so R1(l) measures the write of block l,
which produces h_{l+1}.
  pre-formation : l+1 <  j   (denominator h_{l+1} still below half the peak sink)
  constructor   : l+1 == j   (block that first lifts the sink past half its peak)
  restorer      : l   >= j   (ablated input was the formed sink)
Rule reproduced verbatim from stage6_width_scorecard_v002: formation = first layer with
baseline >= 0.3*max, width = contiguous R1>=0.5 run nearest formation. j = first layer >= 0.5*max
(abrupt_jump_profile_v001).
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "results"
THR = 0.5

core = json.load(open(R / "stage4_ignition_scan_v001.json"))
sources = {t: (core[t], "stage4_ignition_scan_v001.json") for t in core}
for t in ["gptneo13B", "opt13B", "bloom17B", "falcon7B", "phi2", "gptj6B", "gemma2_2B"]:
    sources[t] = (json.load(open(R / f"stage6_regen_{t}_v001.json")), f"stage6_regen_{t}_v001.json")
sources["mistral7B"] = (json.load(open(R / "mistral_bos_remeasure_v001.json")), "mistral_bos_remeasure_v001.json")
score = json.load(open(R / "stage6_width_scorecard_v002.json"))["per_model"]


def runs(r1, nL):
    # same eligibility as run_stage6_regen.regen_metrics: 1 <= l <= nL-2 (boundary excluded)
    reg = [l for l in sorted(r1) if 1 <= l <= nL - 2 and r1[l] >= THR]
    out = []
    for l in reg:
        if out and l == out[-1][-1] + 1:
            out[-1].append(l)
        else:
            out.append([l])
    return out


res = {}
for tag, (d, src) in sources.items():
    base = {int(k): v for k, v in d["baseline_sink_rms"].items()}
    r1 = {int(k): v for k, v in d["R1_by_layer"].items()}
    peak = max(base.values())
    form = min(l for l in base if l >= 1 and base[l] >= 0.3 * peak)
    j = min(l for l in base if base[l] >= 0.5 * peak)
    rs = runs(r1, d["n_layers"])
    run = min(rs, key=lambda r: min(abs(r[0] - form), abs(r[-1] - form))) if rs else []
    layers = []
    for l in run:
        role = "pre" if l + 1 < j else ("constructor" if l + 1 == j else "restorer")
        layers.append({"l": l, "R1": round(r1[l], 4), "role": role,
                       "input_frac_peak": round(base[l] / peak, 4),
                       "denom_frac_peak": round(base[l + 1] / peak, 4)})
    n = {k: sum(x["role"] == k for x in layers) for k in ("pre", "constructor", "restorer")}
    res[tag] = {
        "norm": score[tag]["norm"], "source": src, "peak": round(peak, 2), "formation_0.3": form, "jump_j": j,
        "width_locked_recomputed": len(run), "width_locked_scorecard": score[tag]["width_locked"],
        "run_layers": layers, "n_pre": n["pre"], "n_constructor": n["constructor"], "n_restorer": n["restorer"],
        "width_from_constructor": n["constructor"] + n["restorer"],
        "max_R1_restorer_j_jplus1": round(max(r1.get(j, 0), r1.get(j + 1, 0)), 4),
        "max_denom_frac_among_pre": max((x["denom_frac_peak"] for x in layers if x["role"] == "pre"), default=None),
    }

out = R / "rebuttal_width_decomp_v001.json"
assert not out.exists(), f"{out} exists; bump version"
json.dump({"_meta": {"desc": __doc__.strip(), "thr": THR}, "per_model": res}, open(out, "w"), indent=1)

print(f"{'model':11s} {'norm':4s} j  W  pre con res  W_from_con  maxDenomPre  R1pre")
for t, v in res.items():
    pre = [x for x in v["run_layers"] if x["role"] == "pre"]
    print(f"{t:11s} {v['norm']:4s} {v['jump_j']:2d} {v['width_locked_recomputed']:2d}"
          f"{'' if v['width_locked_recomputed'] == v['width_locked_scorecard'] else '!'}"
          f"  {v['n_pre']:3d} {v['n_constructor']:3d} {v['n_restorer']:3d}  {v['width_from_constructor']:5d}"
          f"      {v['max_denom_frac_among_pre'] if pre else '-':>7}   {[x['R1'] for x in pre]}")
print("saved", out)
