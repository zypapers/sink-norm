"""Cluster count K at several merge cutoffs tau.
Same pipeline as the depth profiles (depth_profiles.py,
unchanged): same prompt suite, same outlier dims (top-4 by pooled E[h^2] at the ME layer from the first 20 prompts of
all domains), same fixed 128-token content slice, same post-block residual stream, fp64 geometry.

Only K is recomputed. cluster_count() already cuts one average-linkage dendrogram at every tau in TAU_GRID_DEG, so the
default tau*=30 deg value is reproduced and checked against the saved depth-profile means (sanity check, reported in the JSON).

Per model, prose domain (the domain of the paper's clustering tests), views raw / proj_k2 / proj_k4:
  - mean K profile + bootstrap 95% CI (B=1000, seed 0) at each tau;
  - non-monotonicity test (raw), as results/stage2_nonmonotonicity_v001.json: an interior layer's CI lies strictly
    above both endpoints' CIs;
  - net direction (proj_k4, as results/stage2_theory_reaudit_v001.json): mean K at last layer minus first layer.

Usage: python3 src/analysis/camera_cutoff_sweep.py --tag gpt2medium    (one model per invocation, < 10 min each)
Writes results/camera_cutoff_sweep_<tag>_v001.json (never overwrites).
"""
import os, sys, json, argparse, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("", "../observables", "../models", "../data"):
    sys.path.insert(0, os.path.join(HERE, sub))
from adapters import ResidualStreamAdapter
from geometry import cluster_count, content_token_mask, project_out
from build_prompts import load_prompts
from depth_profiles import outlier_dims_at_ME, N_FIX, RESULTS

MODELS = {"gpt2medium": ("gpt2-medium", "gpt2"), "pythia14b": ("EleutherAI/pythia-1.4b", "gpt_neox"),
          "Llama321B": ("meta-llama/Llama-3.2-1B", "llama"), "Llama318B": ("meta-llama/Llama-3.1-8B", "llama"),
          "Qwen38B": ("Qwen/Qwen3-8B", "qwen3")}
TAUS = (20, 25, 30, 35, 40, 45)
VIEWS = (0, 2, 4)                      # 0 = raw; k = project top-k outlier dims


def prompt_K(res, outliers, Ls):
    out = {k: {t: [] for t in TAUS} for k in VIEWS}
    for k in VIEWS:
        for L in Ls:
            H = res[L]
            Hp = H if k == 0 else project_out(H, indices=outliers[:k])
            cidx = np.where(content_token_mask(Hp))[0][:N_FIX]
            if len(cidx) < N_FIX:
                for t in TAUS:
                    out[k][t].append(np.nan)
                continue
            Kt = cluster_count(Hp[cidx], n_min=8, tau_grid_deg=TAUS)["K_of_tau"]
            for t in TAUS:
                out[k][t].append(Kt[t])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out_path = os.path.join(RESULTS, f"camera_cutoff_sweep_{a.tag}_v001.json")
    assert not os.path.exists(out_path), f"refusing to overwrite {out_path}"
    name, fam = MODELS[a.tag]
    t0 = time.time()
    bd = load_prompts()
    all_prompts = [p for ps in bd.values() for p in ps]
    ad = ResidualStreamAdapter(name, family=fam, device=a.device, dtype=torch.bfloat16)
    me_layer, outliers = outlier_dims_at_ME(ad, all_prompts[:min(20, len(all_prompts))])
    saved = json.load(open(os.path.join(RESULTS, f"stage2_depth_profiles_{a.tag}_v001.json")))
    prompts = bd["prose"]
    acc = {k: {t: [] for t in TAUS} for k in VIEWS}
    Ls = None
    SL = 2 * N_FIX
    with ThreadPoolExecutor(max_workers=min(24, os.cpu_count() or 8)) as ex:
        for i in range(0, len(prompts), 24):
            ress = []
            for p in prompts[i:i + 24]:
                res, _ = ad.residuals(p)
                if Ls is None:
                    Ls = sorted(res)
                ress.append({L: H[:SL].copy() for L, H in res.items()})
                del res
            for pr in ex.map(lambda r: prompt_K(r, outliers, Ls), ress):
                for k in VIEWS:
                    for t in TAUS:
                        acc[k][t].append(pr[k][t])
    ad.close()

    rng = np.random.default_rng(0)
    prof, verdict = {}, {}
    for k in VIEWS:
        view = "raw" if k == 0 else f"proj_k{k}"
        prof[view], verdict[view] = {}, {}
        for t in TAUS:
            A = np.array(acc[k][t], float)                        # [prompt, layer]
            mean = np.nanmean(A, 0)
            boots = np.array([np.nanmean(A[rng.integers(0, A.shape[0], A.shape[0])], 0) for _ in range(1000)])
            lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
            prof[view][str(t)] = dict(mean=mean.tolist(), ci_lo=lo.tolist(), ci_hi=hi.tolist())
            end_hi = max(hi[0], hi[-1]); end_lo = min(lo[0], lo[-1])
            verdict[view][str(t)] = dict(
                interior_peak_above_both_endpoints=bool((lo[1:-1] > end_hi).any()),
                interior_valley_below_both=bool((hi[1:-1] < end_lo).any()),
                K_first=float(mean[0]), K_last=float(mean[-1]), net=float(mean[-1] - mean[0]),
                K_interior_max=float(mean[1:-1].max()), K_interior_min=float(mean[1:-1].min()))
    # sanity: tau=30 must reproduce the saved depth-profile prose means (same prompts, same pipeline)
    chk = {}
    for k in VIEWS:
        view = "raw" if k == 0 else f"proj_k{k}"
        s = np.array(saved["domains"]["prose"][view]["K"]["mean"], float)
        m = np.array(prof[view]["30"]["mean"], float)
        chk[view] = dict(max_abs_diff_vs_stage2=float(np.nanmax(np.abs(s - m))), stage2_K_first=float(s[0]),
                         stage2_K_last=float(s[-1]))
    o = dict(_meta=dict(desc=__doc__.split("\n")[0] + " Cluster-count cutoff sweep.",
                        model=name, tag=a.tag, n_prompts=len(prompts), domain="prose", n_fix=N_FIX, taus_deg=list(TAUS),
                        views=["raw" if k == 0 else f"proj_k{k}" for k in VIEWS], ME_layer=me_layer, outlier_dims=outliers,
                        stage2_outlier_dims=saved["outlier_dims"], stage2_ME_layer=saved["ME_layer"],
                        layers=Ls, dtype="bf16 forward, fp64 geometry", runtime_s=round(time.time() - t0, 1),
                        script="src/analysis/camera_cutoff_sweep.py"),
             profile=prof, verdict=verdict, tau30_reproduces_stage2=chk)
    json.dump(o, open(out_path, "w"))
    print(a.tag, "outliers", outliers, "stage2", saved["outlier_dims"], "| tau30 check",
          {v: round(c["max_abs_diff_vs_stage2"], 3) for v, c in chk.items()})
    for view in verdict:
        print(" ", view, {t: (v["interior_peak_above_both_endpoints"], round(v["net"], 1)) for t, v in verdict[view].items()})
    print(f"  {time.time() - t0:.0f}s -> {os.path.relpath(out_path)}")


if __name__ == "__main__":
    main()
