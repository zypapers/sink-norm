"""VALIDATE the one-block restoration probe R_1, the instrument behind the
LayerNorm-RMSNorm comparison, with the same checks the 5 geometry
observables passed:

  (1) Test-retest reproducibility: B bootstrap prompt resamples -> width distribution (median + CI) and
      mean pairwise Spearman of the R_1(L) profiles across resamples. Bar: >= 0.90.
  (2) Domain stability: R_1 width on prose / code / technical; is the WIDE/NARROW class stable?
  (3) bf16-vs-fp32 agreement: max per-layer |Delta R_1| and width agreement (geometry protocol mandates
      fp32; R_1 was computed in bf16, so this checks that choice).

Each model is loaded once per dtype; forward passes only, no training. >10 min for the full set.
Writes results/validate_R1_v001.json.

Usage:
  python3 src/interventions/validate_R1.py --device cuda:0                 # 5 core models, full battery
  python3 src/interventions/validate_R1.py --device cuda:0 --smoke         # GPT-2 only, quick correctness
  python3 src/interventions/validate_R1.py --device cuda:0 --models all    # all 13 (adds width CIs)
"""
import sys, os, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "models"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import warnings; warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
from depth_profiles import outlier_dims_at_ME
from build_prompts import load_prompts
from run_stage4_pathB import MAX_TOKENS
from run_stage6_regen import regen_metrics
from intervention import InterventionAdapter
from adapters import ResidualStreamAdapter
from run_stage4_pathB import MODELS as LOCKED_MODELS
LOCKED = {m["tag"]: m for m in LOCKED_MODELS}   # anchor dims/origin the paper used

# 5 core anchors + the extended set (name, family) — norm/pred only used for the class check
CORE = [
    dict(tag="gpt2medium", name="gpt2-medium",              family="gpt2",  norm="LayerNorm", pred="WIDE"),
    dict(tag="pythia14b",  name="EleutherAI/pythia-1.4b",   family="gpt_neox", norm="LayerNorm", pred="WIDE"),
    dict(tag="Llama321B",  name="meta-llama/Llama-3.2-1B",  family="llama", norm="RMSNorm", pred="NARROW"),
    dict(tag="Llama318B",  name="meta-llama/Llama-3.1-8B",  family="llama", norm="RMSNorm", pred="NARROW"),
    dict(tag="Qwen38B",    name="Qwen/Qwen3-8B",            family="qwen3", norm="RMSNorm", pred="NARROW"),
]
EXTENDED = [
    dict(tag="gptneo13B", name="EleutherAI/gpt-neo-1.3B", family="gpt_neo", norm="LayerNorm", pred="WIDE"),
    dict(tag="gptj6B",    name="EleutherAI/gpt-j-6b",     family="gptj",    norm="LayerNorm", pred="WIDE"),
    dict(tag="opt13B",    name="facebook/opt-1.3b",       family="opt",     norm="LayerNorm", pred="WIDE"),
    dict(tag="bloom17B",  name="bigscience/bloom-1b7",    family="bloom",   norm="LayerNorm", pred="WIDE"),
    dict(tag="mistral7B", name="mistralai/Mistral-7B-v0.1", family="mistral", norm="RMSNorm", pred="NARROW"),
    dict(tag="gemma2_2B", name="google/gemma-2-2b",       family="gemma2",  norm="RMSNorm+sandwich", pred="NARROW"),
    dict(tag="falcon7B",  name="tiiuae/falcon-7b",        family="falcon",  norm="LayerNorm(parallel)", pred="WIDE"),
    dict(tag="phi2",      name="microsoft/phi-2",         family="phi",     norm="LayerNorm", pred="WIDE"),
]


def r1_profile(ad, prompts, dims, nL):
    """base sink-RMS per layer + R_1(L)=||h_{L+1}(ablate@L)||/||h_{L+1}(base)|| on the outlier dims.
    Replicates diag_ignition_scan.scan_model's inner logic on an already-loaded adapter."""
    ad.set_dose(1.0)
    base = {L: [] for L in range(nL + 1)}
    for p in prompts:
        res, _ = ad.residuals(p)
        for L in range(nL + 1):
            base[L].append(float(np.sqrt(np.mean(res[L][0, dims] ** 2))))
    base = {L: float(np.mean(v)) for L, v in base.items()}
    R1 = {}
    for L in range(1, nL):
        ad.set_dose(0.0); ad.set_ablate_once_at(L)
        fr = []
        for p in prompts:
            res, _ = ad.residuals(p)
            b = base[L + 1]
            fr.append(float(np.sqrt(np.mean(res[L + 1][0, dims] ** 2))) / b if b else np.nan)
        R1[L] = float(np.nanmean(fr))
    ad.set_dose(1.0)
    return base, R1


def build(cfg, device, dtype, dims, origin, nL):
    ad = InterventionAdapter(cfg["name"], cfg["family"], dims, origin, device=device, dtype=dtype)
    ad.max_ctx = min(ad.max_ctx, MAX_TOKENS)
    return ad


def validate_one(cfg, device, resamples, pool, rng, do_domains, do_dtype, smoke):
    dpool = load_prompts(["prose"]).get("prose", [])[:pool]
    if cfg["tag"] in LOCKED:              # anchor: use the exact dims/origin the paper's widths came from
        lk = LOCKED[cfg["tag"]]; origin, dims, nL, dim_src = lk["origin"], lk["dims"], lk["n_layers"], "locked"
    else:                                 # extended: recompute (mirrors run_stage6_regen)
        rd = ResidualStreamAdapter(cfg["name"], family=cfg["family"], device=device, dtype=torch.bfloat16)
        nL = rd.n_layers
        origin, dims = outlier_dims_at_ME(rd, dpool[:16]); dim_src = "recomputed"
        del rd
        torch.cuda.empty_cache() if device.startswith("cuda") else None

    out = {"tag": cfg["tag"], "norm": cfg["norm"], "pred": cfg["pred"], "n_layers": nL,
           "outlier_dims": dims, "origin": int(origin), "dim_source": dim_src}

    # --- primary dtype (bf16): test-retest bootstrap + domains ---
    ad = build(cfg, device, torch.bfloat16, dims, origin, nL)
    profs, widths = [], []
    B = 1 if smoke else resamples
    for b in range(B):
        idx = rng.integers(0, len(dpool), size=min(24, len(dpool)))
        pr = [dpool[i] for i in idx]
        base, R1 = r1_profile(ad, pr, dims, nL)
        m = regen_metrics(R1, base, nL)
        profs.append([R1[L] for L in range(1, nL)]); widths.append(m["width"])
    # pairwise Spearman across resamples
    rhos = []
    for i in range(len(profs)):
        for j in range(i + 1, len(profs)):
            r = spearmanr(profs[i], profs[j]).correlation
            if r == r: rhos.append(float(r))
    out["testretest"] = {"widths": widths, "width_median": float(np.median(widths)),
                         "width_lo": float(np.min(widths)), "width_hi": float(np.max(widths)),
                         "mean_pairwise_spearman": float(np.mean(rhos)) if rhos else None,
                         "n_resamples": B}

    if do_domains and not smoke:
        dom_w = {}
        for dom in ["prose", "code", "technical"]:
            dp = load_prompts([dom]).get(dom, [])[:24]
            if not dp: continue
            base, R1 = r1_profile(ad, dp, dims, nL)
            dom_w[dom] = regen_metrics(R1, base, nL)["width"]
        out["domain_widths"] = dom_w
    ad.close(); del ad
    torch.cuda.empty_cache() if device.startswith("cuda") else None

    # --- bf16 vs fp32 on the same 24 prose prompts ---
    if do_dtype and not smoke:
        pr = dpool[:24]
        ad16 = build(cfg, device, torch.bfloat16, dims, origin, nL)
        b16, R16 = r1_profile(ad16, pr, dims, nL); ad16.close(); del ad16
        torch.cuda.empty_cache() if device.startswith("cuda") else None
        ad32 = build(cfg, device, torch.float32, dims, origin, nL)
        b32, R32 = r1_profile(ad32, pr, dims, nL); ad32.close(); del ad32
        torch.cuda.empty_cache() if device.startswith("cuda") else None
        dev = [abs(R16[L] - R32[L]) for L in R16]
        out["bf16_vs_fp32"] = {"max_abs_dR1": float(np.max(dev)), "mean_abs_dR1": float(np.mean(dev)),
                               "width_bf16": regen_metrics(R16, b16, nL)["width"],
                               "width_fp32": regen_metrics(R32, b32, nL)["width"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--models", default="core", choices=["core", "all"])
    ap.add_argument("--resamples", type=int, default=8)
    ap.add_argument("--pool", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tags", default="", help="comma-separated tags to restrict to (e.g. pythia14b)")
    ap.add_argument("--out", default="", help="override output filename")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    models = CORE if a.models == "core" else (CORE + EXTENDED)
    if a.smoke: models = [CORE[0]]
    if a.tags: models = [m for m in (CORE + EXTENDED) if m["tag"] in a.tags.split(",")]
    res = []
    for cfg in models:
        print(f"[validate_R1] {cfg['tag']} ...", flush=True)
        try:
            res.append(validate_one(cfg, a.device, a.resamples, a.pool, rng,
                                    do_domains=True, do_dtype=True, smoke=a.smoke))
        except Exception as e:
            print(f"  FAILED {cfg['tag']}: {e}", flush=True)
            res.append({"tag": cfg["tag"], "error": str(e)})
    outp = os.path.join(os.path.dirname(__file__), "..", "..", "results",
                        a.out or ("validate_R1_smoke_v001.json" if a.smoke else "validate_R1_v001.json"))
    json.dump(res, open(outp, "w"), indent=2)
    print("wrote", outp)
    # quick verdict table
    print(f"\n{'model':12s} {'width(med[lo,hi])':18s} {'testretest_rho':>14s} {'domains':>16s} {'bf16-fp32 maxdR1':>16s}")
    for r in res:
        if "error" in r: print(f"{r['tag']:12s} ERROR {r['error'][:40]}"); continue
        tr = r["testretest"]; dm = r.get("domain_widths", {}); dt = r.get("bf16_vs_fp32", {})
        print(f"{r['tag']:12s} {str(tr['width_median'])+'['+str(tr['width_lo'])+','+str(tr['width_hi'])+']':18s} "
              f"{str(round(tr['mean_pairwise_spearman'],3) if tr['mean_pairwise_spearman'] else 'NA'):>14s} "
              f"{str(dm):>16s} {str(round(dt.get('max_abs_dR1',-1),3)):>16s}")


if __name__ == "__main__":
    main()
