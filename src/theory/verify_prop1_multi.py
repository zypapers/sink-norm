"""Proposition 1 stated for a general outlier set O (the paper's O has four coordinates).
Numerical check of the two identities, eps = 0, offset beta = 0:
  RMSNorm   : y_{-O} = sqrt(1 - alpha^2) * y0_{-O},  alpha = ||M_O|| / ||h||
  LayerNorm : y_{-O} = (sigma_c / sigma) * y0_{-O} - (sum_p M_p / (D sigma)) * g_{-O}
with h = c + sum_{p in O} M_p e_p, c_O = 0, y0 = Norm(c), sigma_c = std(c), sigma = std(h).
Writes results/prop1_multi_verify_v001.json (never overwrites).
"""
import json, os
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "prop1_multi_verify_v001.json")
assert not os.path.exists(OUT)
rng = np.random.default_rng(0)
errs = []
for D in (64, 768, 4096):
    for k in (1, 2, 4, 8):
        for scale in (1.0, 50.0, 1e3):
            O = rng.choice(D, k, replace=False)
            keep = np.setdiff1d(np.arange(D), O)
            c = rng.normal(size=D); c[O] = 0
            M = np.zeros(D); M[O] = rng.normal(scale=scale, size=k)
            h = c + M; g = rng.normal(size=D)
            rms = lambda x: g * x / np.sqrt(np.mean(x ** 2))
            ln = lambda x: g * (x - x.mean()) / x.std()
            a = np.linalg.norm(M) / np.linalg.norm(h)
            e_rms = np.max(np.abs(rms(h)[keep] - np.sqrt(1 - a ** 2) * rms(c)[keep])) / np.max(np.abs(rms(h)[keep]))
            e_ln = np.max(np.abs(ln(h)[keep] - ((c.std() / h.std()) * ln(c)[keep] - (M.sum() / (D * h.std())) * g[keep]))) \
                / np.max(np.abs(ln(h)[keep]))
            errs.append(dict(D=D, k=int(k), scale=scale, rel_err_rms=float(e_rms), rel_err_ln=float(e_ln)))
o = dict(_meta=dict(desc=__doc__, script="src/theory/verify_prop1_multi.py"), cases=errs,
         max_rel_err_rms=max(e["rel_err_rms"] for e in errs), max_rel_err_ln=max(e["rel_err_ln"] for e in errs))
json.dump(o, open(OUT, "w"), indent=1)
print("max rel err RMS", o["max_rel_err_rms"], "LN", o["max_rel_err_ln"], "over", len(errs), "cases")
