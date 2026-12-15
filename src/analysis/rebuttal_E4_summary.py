"""Width class and formed-sink census across outlier-set sizes k in {1,2,3,4,8}.
k=4 = published values (stage6_width_scorecard_v002, stage7_mechanism_census_v002; Gemma-2 and its census from
rebuttal_bos_gemma2_2B_v001). Writes results/rebuttal_E4_summary_v001.json."""
import glob, json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
score = json.load(open(os.path.join(R, "stage6_width_scorecard_v002.json")))["per_model"]
census = json.load(open(os.path.join(R, "stage7_mechanism_census_v002.json")))["census_maxR1_j_jplus1"]
census["mistral7B"] = census.pop("mistral7B_withBOS")
g = json.load(open(os.path.join(R, "rebuttal_bos_gemma2_2B_v001.json")))
rows = {}
for f in sorted(glob.glob(os.path.join(R, "rebuttal_outlier_k_*_v001.json"))):
    d = json.load(open(f)); t = d["tag"]
    k4 = (g["width"], g["census_maxR1_j_jplus1"]) if t == "gemma2_2B" else (score[t]["width_locked"], census[t])
    per = {int(k): (v["width"], v["census_maxR1_j_jplus1"]) for k, v in d["per_k"].items()}
    per[4] = k4
    rows[t] = dict(norm=d["norm"], width={k: per[k][0] for k in sorted(per)}, census={k: per[k][1] for k in sorted(per)})
out = dict(_meta=dict(desc=__doc__.strip()), per_model=rows)
for norm in ("LN", "RMS"):
    c = [v for r in rows.values() if r["norm"] == norm for v in r["census"].values()]
    out[f"{norm}_census_range_all_k"] = [min(c), max(c)]
    out[f"{norm}_class_flips"] = [t for t, r in rows.items() if r["norm"] == norm and len({w >= 3 for w in r["width"].values()}) > 1]
json.dump(out, open(os.path.join(R, "rebuttal_E4_summary_v001.json"), "w"), indent=1)
for t, r in rows.items():
    print(f"{t:11s} {r['norm']:3s} width {list(r['width'].values())}  census {[round(x, 3) for x in r['census'].values()]}")
print({k: v for k, v in out.items() if k != 'per_model' and k != '_meta'})
