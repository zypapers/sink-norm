"""Mechanism and consequence of the normalization difference in sink construction.

For each model, using its own sink dims + formation layer (from the saved stage6_regen / stage4_ignition_scan results):
  (1) norm_anchor: at the sink token & formation layer, how much the norm denominator drops if the
      sink dims are removed = 1 - D(without sink)/D(with sink), D computed per the model's norm type
      (RMS: sqrt(mean x^2); LN: std after centering). High = the sink anchors the norm scale.
  (2) fragility: ppl increase when the sink dims are ablated (dose 0) at the formation layer only.
      A WIDE-build model regenerates -> low damage (robust); a NARROW-build model does not -> the sink
      stays gone -> high damage (fragile).
Predicted: fragility ANTI-correlates with regen-zone width (narrow -> fragile), tying sink
construction to collapse under sink suppression. Correlates width vs fragility vs norm_anchor across models.
Reuses cached weights only (skips models whose weights aren't loadable). Saves results/stage6_mechanism_v001.json.
"""
import sys, os, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import warnings; warnings.filterwarnings("ignore")
from intervention import InterventionAdapter
from build_prompts import load_prompts

RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "results")
# family + norm per model, and where to read (dims, origin, width)
NORM = {"gpt2medium": "LN", "pythia14b": "LN", "gptneo13B": "LN", "gptj6B": "LN", "opt13B": "LN",
        "bloom17B": "LN", "falcon7B": "LN", "phi2": "LN",
        "Llama321B": "RMS", "Llama318B": "RMS", "Qwen38B": "RMS", "mistral7B": "RMS", "gemma2_2B": "RMS",
        "olmo2_7B": "RMS"}
FAMILY = {"gpt2medium": "gpt2", "pythia14b": "gpt_neox", "gptneo13B": "gpt_neo", "gptj6B": "gptj",
          "opt13B": "opt", "bloom17B": "bloom", "falcon7B": "falcon", "phi2": "phi",
          "Llama321B": "llama", "Llama318B": "llama", "Qwen38B": "qwen3", "mistral7B": "mistral", "gemma2_2B": "gemma2",
          "olmo2_7B": "olmo2"}
NAME = {"gpt2medium": "gpt2-medium", "pythia14b": "EleutherAI/pythia-1.4b", "gptneo13B": "EleutherAI/gpt-neo-1.3B",
        "gptj6B": "EleutherAI/gpt-j-6b", "opt13B": "facebook/opt-1.3b", "bloom17B": "bigscience/bloom-1b7",
        "falcon7B": "tiiuae/falcon-7b", "phi2": "microsoft/phi-2", "Llama321B": "meta-llama/Llama-3.2-1B",
        "Llama318B": "meta-llama/Llama-3.1-8B", "Qwen38B": "Qwen/Qwen3-8B", "mistral7B": "mistralai/Mistral-7B-v0.1",
        "gemma2_2B": "google/gemma-2-2b", "olmo2_7B": "allenai/OLMo-2-1124-7B"}


CORE_DIMS = {"gpt2medium": [268, 238, 580, 265], "pythia14b": [1317, 1211, 1514, 608],
             "Llama321B": [400, 698, 2029, 1159], "Llama318B": [788, 1384, 4062, 290],
             "Qwen38B": [2276, 233, 1838, 4081]}
CORE_WIDTH = {"gpt2medium": 5, "pythia14b": 4, "Llama321B": 1, "Llama318B": 1, "Qwen38B": 1}  # verified


def _formation(base):
    """first layer with sink magnitude >= 0.3*peak (consistent origin for all models)."""
    b = {int(k): v for k, v in base.items()}; mx = max(b.values())
    return next((L for L in sorted(b) if L >= 1 and b[L] >= 0.3 * mx), None)


def load_cfg(tag):
    """Return (dims, formation_layer, width) — formation from the baseline sink-magnitude profile."""
    p6 = os.path.join(RESULTS, f"stage6_regen_{tag}_v001.json")
    if os.path.exists(p6):
        d = json.load(open(p6))
        return d["outlier_dims"], _formation(d["baseline_sink_rms"]), d.get("width")
    scan = os.path.join(RESULTS, "stage4_ignition_scan_v001.json")
    if os.path.exists(scan) and tag in CORE_DIMS:
        s = json.load(open(scan))
        if tag in s:
            return CORE_DIMS[tag], _formation(s[tag]["baseline_sink_rms"]), CORE_WIDTH[tag]
    return None


def norm_denom(x, dims, norm):
    """model's norm denominator on vector x, and with the sink dims removed."""
    x = np.asarray(x, np.float64)
    keep = np.ones(len(x), bool); keep[dims] = False
    if norm == "RMS":
        D = np.sqrt(np.mean(x ** 2)); Dw = np.sqrt(np.mean(x[keep] ** 2))
    else:  # LN: center then std
        D = np.std(x); Dw = np.std(x[keep])
    return float(D), float(Dw)


def run_one(tag, prompts, device, dtype):
    cfg = load_cfg(tag)
    if cfg is None:
        return None
    dims, origin, width = cfg
    ad = InterventionAdapter(NAME[tag], FAMILY[tag], dims, origin, device=device, dtype=dtype)
    ad.max_ctx = min(ad.max_ctx, 256)
    # (1) norm_anchor at sink token, formation layer, dose 1 (baseline)
    ad.set_dose(1.0); ad.set_ablate_once_at(origin)
    anchors = []; base_ppl = []
    for p in prompts:
        res, ppl, _ = ad.forward_all(p); base_ppl.append(ppl)
        x = res[origin][0]                                   # sink token residual at formation layer
        D, Dw = norm_denom(x, dims, NORM[tag])
        if D > 0:
            anchors.append(1 - Dw / D)
    bp = float(np.mean(base_ppl))
    # (2) fragility: single-layer sink ablation (dose 0) at formation -> ppl increase
    ad.set_dose(0.0); ad.set_ablate_once_at(origin)
    supp_ppl = float(np.mean([ad.perplexity(p) for p in prompts]))
    ad.close()
    return dict(tag=tag, norm=NORM[tag], width=width, norm_anchor=float(np.mean(anchors)),
                base_ppl=bp, supp_ppl=supp_ppl, fragility=float((supp_ppl - bp) / bp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    prompts = load_prompts(["prose"])["prose"][:16]
    tags = list(NORM) if args.models == "all" else args.models.split(",")
    out = []
    for tag in tags:
        try:
            r = run_one(tag, prompts, args.device, dtype)
        except Exception as e:
            print(f"[skip] {tag}: {type(e).__name__}: {str(e)[:120]}"); continue
        if r is None:
            print(f"[skip] {tag}: no cfg"); continue
        out.append(r)
        print(f"  {tag:12s} {r['norm']:4s} width={str(r['width']):>4} norm_anchor={r['norm_anchor']:.3f} "
              f"fragility(ppl+)={r['fragility']*100:>+9.1f}%", flush=True)
    if len(out) >= 3:
        w = np.array([o["width"] for o in out if o["width"] is not None], float)
        fr = np.array([np.log10(1 + max(o["fragility"], 0)) for o in out if o["width"] is not None])
        an = np.array([o["norm_anchor"] for o in out if o["width"] is not None])
        from scipy.stats import spearmanr
        print(f"\nSpearman width vs log-fragility: rho={spearmanr(w, fr).correlation:.2f}  "
              f"(predicted NEGATIVE: narrow->fragile)")
        print(f"Spearman width vs norm_anchor:  rho={spearmanr(w, an).correlation:.2f}")
        print(f"Spearman norm_anchor vs log-fragility: rho={spearmanr(an, fr).correlation:.2f}")
    with open(os.path.join(RESULTS, "stage6_mechanism_v001.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved results/stage6_mechanism_v001.json  ({len(out)} models)")


if __name__ == "__main__":
    main()
