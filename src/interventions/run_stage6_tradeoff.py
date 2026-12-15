"""DEEP test — is norm-anchoring the unifying 'pinning strength'?

Tests whether the sink's grip on the normalization (norm_anchor) predicts COLLAPSE-RESISTANCE: do
high-anchor models keep content representations more SPREAD (resisting the mean-field clustering the
theory predicts)? If yes, norm_anchor unifies:
  - collapse-resistance (this test): high anchor -> more spread (geometry stays healthy)
  - perturbation fragility: high anchor -> large damage when the sink is perturbed
  - construction (width sweep): norm type -> how the anchor is built
This was a hypothesis. The paper finds the anchor inconclusive for fragility and detects no rank
association with spread (Sections 3 and 5); failed sink suppression is not evidence for pinning.

Per model, one forward pass: norm_anchor (sink token, formation) + collapse-resistance metrics on
content tokens at 0.75*depth: PR_dir (directional participation ratio, anisotropy-controlled) and
effrank/d (effective rank normalized by hidden dim, to compare across sizes). Correlates across models,
and merges the saved fragility (stage6_mechanism_v001.json). Cached models only.
"""
import sys, os, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "observables"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import warnings; warnings.filterwarnings("ignore")
from intervention import InterventionAdapter
from geometry import content_token_mask
from depth_profiles import pr_fast
from build_prompts import load_prompts
from run_stage6_mechanism import load_cfg, NORM, FAMILY, NAME, norm_denom

RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "results")
NFIX = 64


def effrank_over_d(H):
    """effective rank (participation ratio of covariance eigenvalues) / hidden dim d. Centered."""
    X = np.asarray(H, np.float64); X = X - X.mean(0)
    lam = np.linalg.eigvalsh(np.cov(X, rowvar=False))
    lam = np.maximum(lam, 0)
    er = (lam.sum() ** 2) / (lam ** 2).sum() if (lam ** 2).sum() > 0 else 0.0
    return float(er / X.shape[1])


def run_one(tag, prompts, device, dtype):
    cfg = load_cfg(tag)
    if cfg is None:
        return None
    dims, formation, width = cfg
    ad = InterventionAdapter(NAME[tag], FAMILY[tag], dims, formation, device=device, dtype=dtype)
    ad.max_ctx = min(ad.max_ctx, 256)
    nL = ad.model.config.num_hidden_layers if hasattr(ad.model.config, "num_hidden_layers") else None
    from adapters import FAMILY_PATHS, _get
    nblk = len(_get(ad.model, FAMILY_PATHS[FAMILY[tag]]["blocks"]))
    Lread = max(formation + 1, int(0.75 * nblk))
    ad.set_dose(1.0); ad.set_ablate_once_at(formation)
    anchors, prds, ers = [], [], []
    for p in prompts:
        res, _, _ = ad.forward_all(p)
        x = res[formation][0]
        D, Dw = norm_denom(x, dims, NORM[tag])
        if D > 0:
            anchors.append(1 - Dw / D)
        H = res[Lread]; cidx = np.where(content_token_mask(H))[0][:NFIX]
        if len(cidx) >= 16:
            Hc = H[cidx]
            prds.append(pr_fast(Hc, center=True, unit=True))
            ers.append(effrank_over_d(Hc))
    ad.close()
    return dict(tag=tag, norm=NORM[tag], width=width, norm_anchor=float(np.mean(anchors)),
                PR_dir=float(np.mean(prds)), effrank_d=float(np.mean(ers)), read_L=Lread)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt2medium,pythia14b,Llama321B,Llama318B,Qwen38B,gptneo13B,gemma2_2B,falcon7B,phi2")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    prompts = load_prompts(["prose"])["prose"][:16]
    frag = {o["tag"]: o["fragility"] for o in json.load(open(os.path.join(RESULTS, "stage6_mechanism_v001.json")))} \
        if os.path.exists(os.path.join(RESULTS, "stage6_mechanism_v001.json")) else {}
    out = []
    for tag in args.models.split(","):
        try:
            r = run_one(tag, prompts, args.device, dtype)
        except Exception as e:
            print(f"[skip] {tag}: {type(e).__name__}: {str(e)[:120]}"); continue
        if r is None:
            continue
        r["fragility"] = frag.get(tag)
        out.append(r)
        print(f"  {tag:12s} {r['norm']:4s} anchor={r['norm_anchor']:.3f} PR_dir={r['PR_dir']:6.1f} "
              f"effrank/d={r['effrank_d']:.3f} frag={('%.0f%%'%(r['fragility']*100)) if r['fragility'] is not None else 'NA'}", flush=True)
    if len(out) >= 4:
        from scipy.stats import spearmanr
        an = np.array([o["norm_anchor"] for o in out])
        pr = np.array([o["PR_dir"] for o in out]); er = np.array([o["effrank_d"] for o in out])
        print(f"\nDEEP TEST — norm_anchor vs collapse-resistance:")
        print(f"  Spearman(norm_anchor, PR_dir)    = {spearmanr(an, pr).correlation:+.2f}  (predicted +: anchor->spread)")
        print(f"  Spearman(norm_anchor, effrank/d) = {spearmanr(an, er).correlation:+.2f}  (predicted +)")
        fr = [(o["norm_anchor"], np.log10(1 + max(o["fragility"], 0))) for o in out if o["fragility"] is not None]
        if len(fr) >= 4:
            fa, ff = np.array([x[0] for x in fr]), np.array([x[1] for x in fr])
            print(f"  Spearman(norm_anchor, log-fragility) = {spearmanr(fa, ff).correlation:+.2f}  (the tradeoff other side)")
    with open(os.path.join(RESULTS, "stage6_tradeoff_v001.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved results/stage6_tradeoff_v001.json ({len(out)} models)")


if __name__ == "__main__":
    main()
