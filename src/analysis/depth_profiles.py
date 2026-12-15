"""Batched depth-profile measurement engine.

Computes the full observable suite per layer, in RAW + outlier-projected views
(the band k∈{1,2,3,4}; primary k=2), with bootstrap CIs over prompts, per domain,
per model. Follows the fixed conventions: post-block residual stream, fp64 geometry,
content tokens (sink + massive-activation tokens excluded), fixed-effective-context slice
(removes the length confound), outlier dims identified at the ME/peak layer and propagated.

The FULL run (≥200 prompts × 3 domains × the core model set, bootstrap B≥1000) is a
>10-min batch (src/analysis/run_stage2.py). This module is the
engine + a small CPU smoke that validates it end-to-end on GPT-2 and produces sane profiles.

Observables per (layer, view): K* (cluster count, fixed slice), E_dir (directional smoothing),
E_β off-diag (interaction energy), PR_dir centered, erank_stream, NNC. Plus the per-profile
smoothing DIRECTION (sign of E_dir's depth-slope). NEVER averaged across architectures.
"""
import os, sys, json
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "1")      # 1 BLAS thread/op -> prompt-level threads parallelize
import warnings; warnings.filterwarnings("ignore")
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "observables"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "models"))
from adapters import ResidualStreamAdapter
from geometry import (cluster_count, directional_energy, interaction_energy,
                      participation_ratio, nn_coherence, content_token_mask, project_out,
                      smoothing_direction)

RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "results")
K_BAND = (0, 1, 2, 3, 4)              # 0 = raw; k = project top-k outlier dims (band; primary 2)
N_FIX = 128                            # fixed-effective-context content slice (length-confound control)


def pr_fast(H, center, unit):
    """Participation ratio via eigh of the small n×n Gram instead of SVD-of-X. Verified IDENTICAL
    to participation_ratio()['PR'] to machine precision (incl. sink-dominated STREAM,
    PR=1.008 both) and ~200× faster — valid because PR=(Σλ)²/Σλ² is head-dominated, so the Gram's
    tail-eigenvalue corruption (a concern that is real for ERANK) does not affect PR."""
    X = np.asarray(H, np.float64)
    if unit:
        nrm = np.linalg.norm(X, axis=1); keep = nrm > 1e-12
        X = X[keep] / nrm[keep, None]
    if center and X.shape[0] > 0:
        X = X - X.mean(0)
    N = X.shape[0]
    if N < 1:
        return float("nan")
    G = X @ X.T if N <= X.shape[1] else X.T @ X
    lam = np.maximum(np.linalg.eigvalsh(G), 0.0) / N
    tot = lam.sum()
    return float((tot ** 2) / (lam ** 2).sum()) if tot > 0 else float("nan")


def observables(Hc, Hs):
    """The observable suite on a fixed content slice Hc (n_fix content tokens) and the sink+content
    stream slice Hs. Returns a flat dict of per-layer scalars. PR via the fast eigh-Gram path
    (identical values, ~200× faster than SVD-of-X — the batch bottleneck)."""
    return {
        "K": cluster_count(Hc, n_min=8)["K_star"],
        "E_dir": directional_energy(Hc),
        "E_beta": interaction_energy(Hc)[4.0]["E_offdiag"],
        "PR_dir": pr_fast(Hc, center=True, unit=True),        # anisotropy-controlled content rank
        "PR_stream": pr_fast(Hs, center=False, unit=False),   # sink-domination discriminator (→1 raw)
        "NNC": nn_coherence(Hc, m_min=8)["NNC"],
    }


OBS_NAMES = ("K", "E_dir", "E_beta", "PR_dir", "PR_stream", "NNC")


def _prompt_profile(res, outliers, n_fix, Ls):
    """Per-prompt profile over all (view k, layer, observable). numpy/scipy-only, so the heavy
    calls (linkage, pdist, SVD) release the GIL and a ThreadPoolExecutor across prompts runs them
    concurrently — the ~15–20× speedup that makes the batch practical."""
    out = {k: {o: [] for o in OBS_NAMES} for k in K_BAND}
    for k in K_BAND:
        for L in Ls:
            H = res[L]
            Hp = H if k == 0 else project_out(H, indices=outliers[:k])   # project in raw coords
            cidx = np.where(content_token_mask(Hp))[0][:n_fix]
            if len(cidx) < n_fix:
                for o in OBS_NAMES:
                    out[k][o].append(np.nan)
                continue
            ov = observables(Hp[cidx], Hp[:n_fix + 1])
            for o in OBS_NAMES:
                out[k][o].append(ov[o])
    return out


def _chunks(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def outlier_dims_at_ME(ad, prompts, k_max=4):
    """Identify the top-k_max outlier dims (by pooled E[h^2]) at the ME/peak layer, to propagate."""
    ms_by_L = {}
    for p in prompts:
        res, _ = ad.residuals(p)
        for L, H in res.items():
            ms_by_L.setdefault(L, []).append((H.astype(np.float64) ** 2).mean(0))
    layer_ms = {L: np.mean(v, 0) for L, v in ms_by_L.items()}
    me = max(layer_ms, key=lambda L: (layer_ms[L] / np.median(layer_ms[L])).max())
    top = np.argsort(layer_ms[me])[::-1][:k_max].tolist()
    return int(me), [int(d) for d in top]


def profile_model(model_name, family, prompts_by_domain, device="cuda",
                  dtype=torch.float32, n_boot=500, seed=0, n_fix=N_FIX):
    ad = ResidualStreamAdapter(model_name, family=family, device=device, dtype=dtype)
    all_prompts = [p for ps in prompts_by_domain.values() for p in ps]
    me_layer, top_outliers = outlier_dims_at_ME(ad, all_prompts[:min(20, len(all_prompts))])
    Ls = None
    # forward on GPU (sequential, fast) in chunks; parallelize the CPU observable computation over
    # prompts with a thread pool (heavy scipy/numpy releases the GIL). Slice residuals to 2*n_fix
    # tokens (only the fixed-effective-context slice is profiled) to bound memory.
    tagged = [(p, dom) for dom, ps in prompts_by_domain.items() for p in ps]
    acc = {dom: {k: {o: [] for o in OBS_NAMES} for k in K_BAND} for dom in prompts_by_domain}
    n_workers = min(24, (os.cpu_count() or 8))
    SL = 2 * n_fix
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for chunk in _chunks(tagged, 24):
            ress = []
            for p, dom in chunk:
                res, _ = ad.residuals(p)
                if Ls is None:
                    Ls = sorted(res)
                ress.append((dom, {L: H[:SL].copy() for L, H in res.items()}))   # slice + copy
                del res                                                          # free the full residual now
            profs = list(ex.map(lambda rd: _prompt_profile(rd[1], top_outliers, n_fix, Ls), ress))
            for (dom, _rd), pr in zip(ress, profs):
                for k in K_BAND:
                    for o in OBS_NAMES:
                        acc[dom][k][o].append(pr[k][o])
    ad.close()

    # aggregate: mean profile + bootstrap 95% CI over prompts, per (domain, view, obs)
    rng = np.random.default_rng(seed)
    out = {"model": model_name, "n_layers": ad.n_layers, "ME_layer": me_layer,
           "outlier_dims": top_outliers, "layers": Ls, "n_fix": n_fix, "k_band": list(K_BAND),
           "domains": {}}
    for domain in acc:
        out["domains"][domain] = {}
        for k in K_BAND:
            view = "raw" if k == 0 else f"proj_k{k}"
            out["domains"][domain][view] = {}
            for o, mat in acc[domain][k].items():
                A = np.array(mat, float)                      # [prompt, layer]
                mean = np.nanmean(A, 0)
                boots = np.array([np.nanmean(A[rng.integers(0, A.shape[0], A.shape[0])], 0) for _ in range(n_boot)])
                lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
                entry = {"mean": mean.tolist(), "ci_lo": lo.tolist(), "ci_hi": hi.tolist()}
                if o == "E_dir":
                    entry["smoothing_direction"] = smoothing_direction(mean)   # +1 de-smooth / -1 smooth
                out["domains"][domain][view][o] = entry
    return out


SMOKE = {
    "prose": [
        "The history of the printing press is a story of gradual refinement across centuries in Europe, reshaping how societies stored and transmitted knowledge.",
        "Photosynthesis converts light energy into chemical energy stored in glucose, using chlorophyll to split water and the Calvin cycle to fix carbon dioxide.",
        "The migration of arctic terns spans from pole to pole every year, one of the longest journeys undertaken by any animal on the planet.",
    ],
    "code": [
        "def quicksort(a):\n    if len(a) <= 1:\n        return a\n    pivot = a[len(a)//2]\n    left = [x for x in a if x < pivot]\n    return quicksort(left) + [x for x in a if x == pivot] + quicksort([x for x in a if x > pivot])",
        "In functional programming a pure function has no side effects and its output depends only on its inputs, which makes it easy to test and to compose with others.",
    ],
}


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Depth-profile engine SMOKE — gpt2-medium on {dev} (small prompt set)")
    prof = profile_model("gpt2-medium", "gpt2", SMOKE, device=dev, dtype=torch.float32, n_boot=200, n_fix=24)
    print(f"  ME layer={prof['ME_layer']}, outlier dims={prof['outlier_dims']}, layers={len(prof['layers'])}")
    for domain, views in prof["domains"].items():
        raw = views["raw"]; k2 = views["proj_k2"]
        L = prof["layers"]
        finite = all(np.isfinite(raw[o]["mean"]).any() for o in raw)
        print(f"  [{domain}] finite={finite}  E_dir smoothing_dir={raw['E_dir']['smoothing_direction']:+d}  "
              f"K raw[{L[len(L)//2]}]={raw['K']['mean'][len(L)//2]:.1f} proj_k2={k2['K']['mean'][len(L)//2]:.1f}  "
              f"PR_dir raw={raw['PR_dir']['mean'][len(L)//2]:.1f}")
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, "stage2_depth_profiles_smoke_gpt2medium_v001.json")
    json.dump(prof, open(out, "w"))
    print(f"  saved -> {os.path.relpath(out, os.path.join(os.path.dirname(__file__),'..','..'))}")
    print("  (FULL run: >=200 prompts x 3 domains x core set, B>=1000 -- src/analysis/run_stage2.py)")


if __name__ == "__main__":
    main()
