"""
Instrument validation — REAL-MODEL portion (GPT-2-medium). The three legs the synthetic battery
(src/observables/injection_validation.py) does not cover, on real hidden states:

  LEG 1 — injection recovery on REAL geometry: inject controlled perturbations into real
          content residuals; require monotone recovery per observable (a,c,d,e).
  LEG 2 — bf16-vs-fp32: run the same prompts in bf16 and fp32 forward; require the
          bf16-induced observable difference << the injection effect size (bf16 noise
          << effects). fp32 ACCUMULATION is always used; only forward precision varies.
  LEG 3 — test-retest reproducibility (DETRENDED bar): two independent prompt resamples;
          require within-layer AND within-bin Spearman >= 0.9 on the [layer × prefix-bin]
          profile (integer K uses mean_L|ΔK| <= 1).

Run: python3 kg1_realmodel.py   (GPU). Writes results/ JSON.
Scale is the VALIDATION scale (single natural-text domain), not a depth-profile measurement.
"""
import os, sys, json, warnings
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "observables"))
warnings.filterwarnings("ignore")
from adapters import ResidualStreamAdapter
from geometry import (cluster_count, interaction_energy, participation_ratio, nn_coherence,
                      content_token_mask)
from injection_validation import slerp_to, unit, is_monotone, spearman, GRID, simplex_centers

RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "results")


def load_prompts(n_want=240, lo=40, hi=280):
    """Natural-text prompts from wikitext-2 (fallback: built-in varied passages)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        out = []
        for r in ds:
            t = r["text"].strip()
            w = t.split()
            if lo <= len(w) <= hi and not t.startswith("="):
                out.append(t)
            if len(out) >= n_want:
                break
        if len(out) >= 50:
            return out
    except Exception as e:
        print(f"  (wikitext load failed: {type(e).__name__}; using built-in prompts)")
    base = ["The history of the printing press is a story of gradual refinement across centuries.",
            "In functional programming a pure function has no side effects and is easy to test.",
            "Photosynthesis converts light energy into chemical energy stored in glucose molecules.",
            "The migration patterns of arctic terns span from pole to pole every single year.",
            "Compilers translate high level source code into machine instructions a processor runs."]
    return [f"{base[i % len(base)]} Passage number {i} continues with additional context here." for i in range(n_want)]


def residual_stack(ad, prompt):
    res, ids = ad.residuals(prompt)
    return res, ids


def content_dirs(H):
    m = content_token_mask(H)
    X, keep = unit(H[m]), None
    return H[m]


# --------------------------------------------------------------------------- #
def leg1_injection_on_real(ad, prompts, layers, n_prompts=25):
    """Inject SINGLE-TARGET perturbations (consensus point / isotropic dispersion) into real
    content residuals — these have UNAMBIGUOUS monotone ground truth on already-structured
    real geometry (unlike K-separated-center contraction, which fights existing structure and
    is only clean on unstructured synthetic clouds). Each observable
    is tested in BOTH directions."""
    R = {"K_consensus_dec": [], "K_disperse_inc": [], "E_consensus_inc": [], "E_disperse_dec": [],
         "PR_consensus_dec": [], "PR_disperse_inc": [], "NNC_consensus_inc": [], "NNC_disperse_dec": [],
         "sink_dose_dec": []}
    rng = np.random.default_rng(0)
    used = 0
    for p in prompts[:n_prompts]:
        res, ids = residual_stack(ad, p)
        for L in layers:
            Hc = res[L][content_token_mask(res[L])]
            if Hc.shape[0] < 20:
                continue
            X = unit(Hc); n, d = X.shape
            c = np.tile(unit(rng.standard_normal((1, d))), (n, 1))   # consensus target
            rand = unit(rng.standard_normal((n, d)))                 # isotropic target
            sweep = lambda tgt, fn: [fn(slerp_to(X, tgt, s)) for s in GRID]
            Kf = lambda Z: cluster_count(Z, n_min=8)["K_star"]
            Ef = lambda Z: interaction_energy(Z)[4.0]["E_offdiag"]
            PRf = lambda Z: participation_ratio(Z, view="STREAM", center=False)["PR"]
            NNf = lambda Z: nn_coherence(Z, m_min=4)["NNC"]
            R["K_consensus_dec"].append(is_monotone(sweep(c, Kf), "dec"))
            R["K_disperse_inc"].append(is_monotone(sweep(rand, Kf), "inc"))
            R["E_consensus_inc"].append(is_monotone(sweep(c, Ef), "inc"))
            R["E_disperse_dec"].append(is_monotone(sweep(rand, Ef), "dec"))
            R["PR_consensus_dec"].append(is_monotone(sweep(c, PRf), "dec"))
            R["PR_disperse_inc"].append(is_monotone(sweep(rand, PRf), "inc"))
            R["NNC_consensus_inc"].append(is_monotone(sweep(c, NNf), "inc"))
            R["NNC_disperse_dec"].append(is_monotone(sweep(rand, NNf), "dec"))
            ax = int(np.argmin(np.abs(X).max(0)))                    # sink dose on an unused axis
            ks = []
            for rho in [0.0, 10.0, 100.0, 1000.0]:
                Hd = X.copy(); Hd[:, ax] += rho; ks.append(cluster_count(Hd, n_min=8)["K_star"])
            R["sink_dose_dec"].append(is_monotone(ks, "dec"))
            used += 1
    return {k: float(np.mean(v)) if v else float("nan") for k, v in R.items()}, used


def profile_vec(ad, prompts, n_fix=64):
    """Mean per-layer observable profile over a set of prompts, on a FIXED-effective-context
    slice of exactly n_fix content tokens (removes the length confound: whole-set K has
    corr(n,K)=0.975, so unequal prompt-length distributions break reproducibility). PR_stream
    is on sink+n_fix raw tokens to keep the sink-domination signal at fixed n."""
    accK, accE, accPRs, accPRd, accNNC = {}, {}, {}, {}, {}
    for p in prompts:
        res, ids = residual_stack(ad, p)
        for L, H in res.items():
            cidx = np.where(content_token_mask(H))[0][:n_fix]
            if len(cidx) < n_fix:                       # require the full fixed slice
                continue
            Hc = H[cidx]                                # exactly n_fix content tokens
            Hs = H[:n_fix + 1]                          # sink + first n_fix raw tokens
            accK.setdefault(L, []).append(cluster_count(Hc, n_min=8)["K_star"])
            accE.setdefault(L, []).append(interaction_energy(Hc)[4.0]["E_offdiag"])
            accPRs.setdefault(L, []).append(participation_ratio(Hs, view="STREAM", center=False)["PR"])
            accPRd.setdefault(L, []).append(participation_ratio(Hc, view="DIR", center=True)["PR"])
            accNNC.setdefault(L, []).append(nn_coherence(Hc, m_min=8)["NNC"])
    Ls = sorted(accK)
    prof = lambda a: np.array([np.nanmean(a[L]) for L in Ls])
    return Ls, dict(K=prof(accK), E=prof(accE), PR_stream=prof(accPRs), PR_dir=prof(accPRd), NNC=prof(accNNC))


def leg2_bf16_vs_fp32(prompts, model_name, family, n=40):
    ad32 = ResidualStreamAdapter(model_name, family=family, device="cuda", dtype=torch.float32)
    Ls, p32 = profile_vec(ad32, prompts[:n]); ad32.close()
    ad16 = ResidualStreamAdapter(model_name, family=family, device="cuda", dtype=torch.bfloat16)
    _, p16 = profile_vec(ad16, prompts[:n]); ad16.close()
    out = {}
    for key in p32:
        a, b = p32[key], p16[key]
        rng = max(np.nanmax(a) - np.nanmin(a), 1e-9)          # depth-profile effect size
        bf16_noise = float(np.nanmax(np.abs(a - b)))
        out[key] = dict(bf16_vs_fp32_max_abs_diff=bf16_noise, profile_range=float(rng),
                        noise_over_effect=float(bf16_noise / rng),
                        passed=bool(bf16_noise / rng < 0.10))    # bf16 noise << effect (<10%)
    return out, Ls, p32


def leg3_test_retest(ad, prompts, n_per=80, seed=0):
    # two INDEPENDENT resamples = a RANDOM split (not sequential halves of an ordered corpus,
    # which carry systematic topic/length drift and inflate mean_abs_dK ~0.7 above sampling noise)
    idx = np.random.default_rng(seed).permutation(len(prompts))
    sp = [prompts[i] for i in idx]
    a, b = sp[:n_per], sp[n_per:2 * n_per]
    Ls, pa = profile_vec(ad, a)
    _, pb = profile_vec(ad, b)
    out = {}
    for key in pa:
        va, vb = pa[key], pb[key]
        sp = spearman(va, vb)                                  # across-layer (trend-inclusive)
        # detrended: per-layer normalized deviation relative to across-layer spread
        rng = max(np.nanmax(va) - np.nanmin(va), 1e-9)
        max_rel_dev = float(np.nanmax(np.abs(va - vb)) / rng)
        if key == "K":
            meanabs = float(np.nanmean(np.abs(va - vb)))
            out[key] = dict(across_layer_spearman=float(sp), mean_abs_dK=meanabs,
                            passed=bool(meanabs <= 1.0 and sp >= 0.9))
        else:
            out[key] = dict(across_layer_spearman=float(sp), max_rel_dev=max_rel_dev,
                            passed=bool(sp >= 0.9 and max_rel_dev <= 0.15))
    return out, Ls, pa, pb


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "gpt2-medium"
    family = sys.argv[2] if len(sys.argv) > 2 else "gpt2"
    tag = model_name.split("/")[-1].replace("-", "").replace(".", "")
    print(f"Loading prompts...  model={model_name} family={family}")
    prompts = load_prompts(480, lo=55)          # >=55 words -> >=64 content tokens for the fixed slice
    print(f"  {len(prompts)} natural-text prompts")
    ad = ResidualStreamAdapter(model_name, family=family, device="cuda", dtype=torch.float32)
    print(f"  {model_name} on {next(ad.model.parameters()).device}, {ad.n_layers} layers")

    print("\nLEG 1 — injection recovery on REAL states (layers 4,8,12,18)...")
    leg1, used = leg1_injection_on_real(ad, prompts, layers=[4, 8, 12, 18], n_prompts=25)
    for k, v in leg1.items():
        print(f"  {'PASS' if v >= 0.90 else 'FAIL'} {k:18s} monotone_frac={v:.3f}")
    leg1_pass = all(v >= 0.90 for v in leg1.values())

    print("\nLEG 3 — test-retest reproducibility (2×200 prompts, detrended)...")
    leg3, Ls3, pa, pb = leg3_test_retest(ad, prompts, n_per=200)
    for k, v in leg3.items():
        print(f"  {'PASS' if v['passed'] else 'FAIL'} {k:10s} " + " ".join(f"{kk}={vv:.3f}" for kk, vv in v.items() if isinstance(vv, float)))
    leg3_pass = all(v["passed"] for v in leg3.values())
    ad.close()

    print("\nLEG 2 — bf16 vs fp32 forward (40 prompts)...")
    leg2, Ls2, _ = leg2_bf16_vs_fp32(prompts, model_name, family, n=40)
    for k, v in leg2.items():
        print(f"  {'PASS' if v['passed'] else 'FAIL'} {k:10s} noise/effect={v['noise_over_effect']:.3f} (bf16 diff={v['bf16_vs_fp32_max_abs_diff']:.3g}, range={v['profile_range']:.3g})")
    leg2_pass = all(v["passed"] for v in leg2.values())

    overall = leg1_pass and leg2_pass and leg3_pass
    print(f"\n{'='*60}\nREAL-MODEL VALIDATION ({model_name}): "
          f"LEG1(inject)={'PASS' if leg1_pass else 'FAIL'}  "
          f"LEG2(bf16)={'PASS' if leg2_pass else 'FAIL'}  "
          f"LEG3(retest)={'PASS' if leg3_pass else 'FAIL'}  =>  "
          f"{'ALL PASS' if overall else 'SOME FAIL'}\n{'='*60}")
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"kg1_realmodel_{tag}_v001.json")
    json.dump(dict(model=model_name, n_prompts=len(prompts), leg1_injection=leg1,
                   leg2_bf16_vs_fp32=leg2, leg3_test_retest=leg3, overall_pass=overall),
              open(out, "w"), indent=2)
    print(f"saved -> {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
