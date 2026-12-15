"""Kinetic interaction-strength proxy, saved to JSON with its actual values against the smallness bound.

Proxy (src/kinetic/estimators.py, unchanged): per attention layer at or after the origin layer,
  beta_eff = mean_{heads,positions} ||q|| * mean ||k|| * scaling      (scaling = 1/sqrt(d_head) or the model's own)
and the theorem's left-hand term sup_{n>=1} n^2 I_n(beta_eff), against the universal bound 3 - sqrt(3) of condition
(1.22) in Duerinckx-Geshkovski-Rossi (arXiv 2605.09213, Theorem 1.3).
sup_n a_n is computed in log space (log10), because e^beta overflows a float for beta_eff > ~709 (Pythia). Same prompts as validate_estimators.model_test: 20 iid
key-value retrieval prompts (single-token pool, seed 0), N = 256 tokens, no special tokens.

Usage: python3 src/kinetic/camera_kinetic_proxy.py --tag gpt2medium     (one model per invocation, ~1 min)
Writes results/camera_kinetic_proxy_<tag>_v001.json (never overwrites).
"""
import os, sys, json, math, argparse, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
from estimators import sup_a_n, Estimator, C_UNIV
from scipy.special import ive
from retrieval_task import single_token_pool, build_prompt

MODELS = {  # tag: (hf name, family, origin = jump layer j used throughout the paper)
    "gpt2medium": ("gpt2-medium", "gpt2", 4), "pythia14b": ("EleutherAI/pythia-1.4b", "gpt_neox", 4),
    "Llama321B": ("meta-llama/Llama-3.2-1B", "llama", 2), "Llama318B": ("meta-llama/Llama-3.1-8B", "llama", 2),
    "Qwen38B": ("Qwen/Qwen3-8B", "qwen3", 7)}


def log10_sup_a_n(beta):
    """log10 of sup_{n>=1} n^2 I_n(beta), and its argmax, without forming e^beta: n^2 I_n(beta) = n^2 ive(n,beta) e^beta.
    Same n grid and argmax as estimators.sup_a_n."""
    nmax = int(max(20, 4 * beta + 20))
    ns = np.arange(1, nmax + 1)
    scaled = ns ** 2 * ive(ns, beta)
    k = int(np.argmax(scaled))
    return float(math.log10(scaled[k]) + beta / math.log(10)), int(ns[k])


R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")

ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--device", default="cuda")
a = ap.parse_args()
out_path = os.path.join(R, f"camera_kinetic_proxy_{a.tag}_v001.json")
assert not os.path.exists(out_path), f"refusing to overwrite {out_path}"
name, fam, origin = MODELS[a.tag]
t0 = time.time()
N, n_prompts = 256, 20
est = Estimator(name, fam, origin, device=a.device, dtype=torch.bfloat16, max_ctx=N)
pool = single_token_pool(est.tok, "iid")
rng = np.random.default_rng(0)
npairs = min(40, N // 6, len(pool) // 2)
prompts = [build_prompt(rng, pool, npairs, rng.integers(npairs))[0] for _ in range(n_prompts)]
beta_by_layer, _ = est.measure(prompts)
est.close()
per_layer = {}
for L in sorted(beta_by_layer):
    b = beta_by_layer[L]
    lg, n = log10_sup_a_n(b)
    per_layer[str(L)] = dict(beta_eff=b, sup_a_n=10 ** lg if lg < 300 else None, log10_sup_a_n=lg, argmax_n=n)
betas = [v["beta_eff"] for v in per_layer.values()]
lgs = [v["log10_sup_a_n"] for v in per_layer.values()]
o = dict(_meta=dict(desc=__doc__.split("\n")[0], model=name, tag=a.tag, origin=origin, N=N, n_prompts=n_prompts,
                    prompts="iid key-value retrieval, validate_estimators.model_test recipe, seed 0",
                    script="src/kinetic/camera_kinetic_proxy.py", runtime_s=round(time.time() - t0, 1)),
         bound_C_univ=C_UNIV, per_layer=per_layer,
         beta_eff=dict(min=min(betas), median=float(np.median(betas)), max=max(betas)),
         sup_a_n=dict(min=10 ** min(lgs), log10_min=min(lgs), log10_max=max(lgs),
                      ratio_min_to_bound=10 ** min(lgs) / C_UNIV),
         sup_a_n_at=dict(beta10=sup_a_n(10.0)[0], beta45=sup_a_n(45.0)[0]))
json.dump(o, open(out_path, "w"), indent=1)
print(a.tag, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in o["beta_eff"].items()},
      "log10 sup range", f"{min(lgs):.2f}-{max(lgs):.2f}", "bound", round(C_UNIV, 4), f"{time.time() - t0:.0f}s")
