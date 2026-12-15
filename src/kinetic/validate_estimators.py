"""Validate the kinetic estimators before trusting any condition evaluation:
(A) unit-test sup_a_n / Bessel math against scipy.iv directly (overflow-safe, monotone in beta);
(B) run beta_eff / lambda_eff on GPT-2 iid prompts; check beta_eff>0 & varies, lambda_eff>0 (attn
    decays with distance), and print LHS/RHS/R. Sanity, not science."""
import sys, os, math
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kinetic"))
import warnings; warnings.filterwarnings("ignore")
import torch
from scipy.special import iv
from estimators import sup_a_n, Estimator, lambda_eff_from_decay, evaluate_condition, C_UNIV
from retrieval_task import single_token_pool, build_prompt


def unit_test_bessel():
    print("(A) Bessel / sup_a_n unit test")
    ok = True
    # a_n = n^2 I_n(beta); compare our sup (via ive) to a direct iv-based computation for small beta
    for beta in [0.5, 1.0, 2.0, 4.0]:
        ns = np.arange(1, 60)
        direct = ns ** 2 * iv(ns, beta)         # unscaled (fine for these beta)
        d_sup = float(direct.max()); d_arg = int(ns[np.argmax(direct)])
        s_sup, s_arg = sup_a_n(beta)
        match = abs(d_sup - s_sup) / max(d_sup, 1e-12) < 1e-6 and d_arg == s_arg
        ok = ok and match
        print(f"   beta={beta}: direct sup={d_sup:.5f}@n={d_arg}  ours={s_sup:.5f}@n={s_arg}  {'OK' if match else 'MISMATCH'}")
    # monotone increasing in beta
    sups = [sup_a_n(b)[0] for b in [0.5, 1, 2, 4, 8]]
    mono = all(sups[i] < sups[i + 1] for i in range(len(sups) - 1))
    print(f"   monotone increasing in beta: {sups} -> {'OK' if mono else 'FAIL'}")
    print(f"   PASS(A)" if ok and mono else "   FAIL(A)")
    return ok and mono


def model_test(model="gpt2-medium", family="gpt2", origin=4, n_prompts=20, N=256, device="cuda"):
    print(f"\n(B) estimator on {model} (iid prompts, N~{N}, origin L{origin})")
    est = Estimator(model, family, origin, device=device,
                    dtype=torch.float32 if device == "cpu" else torch.bfloat16, max_ctx=N)
    pool = single_token_pool(est.tok, "iid")
    rng = np.random.default_rng(0)
    npairs = min(40, N // 6, len(pool) // 2)
    prompts = [build_prompt(rng, pool, npairs, rng.integers(npairs))[0] for _ in range(n_prompts)]
    beta_by_layer, attn_by_dist = est.measure(prompts)
    est.close()
    betas = [beta_by_layer[L] for L in sorted(beta_by_layer)]
    lam = lambda_eff_from_decay(attn_by_dist, N=max(attn_by_dist) + 1)
    cond = evaluate_condition(beta_by_layer, lam, origin, est.n_layers)
    print(f"   beta_eff by layer (>=origin): min={min(betas):.2f} max={max(betas):.2f} median={np.median(betas):.2f}")
    print(f"   attn-vs-distance (first few): " +
          " ".join(f"d{d}:{attn_by_dist[d]:.3f}" for d in sorted(attn_by_dist)[:6]))
    print(f"   lambda_eff={lam:.3f} (>0 means attn decays with distance)")
    print(f"   LHS(sum sup_a_n)={cond['LHS']:.3f}  RHS(min(3-sqrt3,2(1-e^-lam)))={cond['RHS']:.3f}  R=LHS/RHS={cond['R']:.3f}")
    checks = [("beta_eff>0", min(betas) > 0), ("beta varies", max(betas) - min(betas) > 1e-3),
              ("lambda_eff>0", np.isfinite(lam) and lam > 0), ("LHS finite>0", cond['LHS'] > 0),
              ("RHS finite>0", np.isfinite(cond['RHS']) and cond['RHS'] > 0)]
    for name, c in checks:
        print(f"     [{'OK' if c else 'FAIL'}] {name}")
    print("   PASS(B)" if all(c for _, c in checks) else "   FAIL(B)")
    return all(c for _, c in checks)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda"); a = ap.parse_args()
    A = unit_test_bessel()
    B = model_test(device=a.device)
    print(f"\nESTIMATOR VALIDATION: {'PASS' if A and B else 'FAIL — do not run the sweep'}")
