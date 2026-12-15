"""DEPTH-RESOLVED read of the pinning release.

The dose sweep (run_stage4_dose.py) reads content geometry only at origin+1 (a single early layer). That likely UNDERCOUNTS the
release (which may accumulate with depth) and may explain Qwen's null. Here: under each model's
MAX IN-GUARDRAIL suppression (its feasible handle, from the dose/window sweeps), compute the paired
content-geometry delta dK(L), dE_dir(L) at EVERY layer vs baseline (dose 1), with bootstrap CI, plus
the perplexity (confirm still in guardrail). Reveals WHERE along depth the pinning release lives and
whether the effect is larger than the origin+1 snapshot showed.

Per-model max-in-guardrail suppression (formation origins; from results/stage4_dose_form_* and
stage4_pathB_*): GPT-2 window w=5 @L4 dose0 (ppl+3.3%); Pythia single @L4 dose0.5 (ppl+4.2%);
Llama-1B single @L2 dose0.7 (ppl+5.9%); Llama-8B single @L2 dose0.6 (ppl+5.6%); Qwen single @L7
dose0.6 (ppl+7.2%). N=200 prose, GPU. Saves results/stage4_depthread_<tag>_v001.json.
"""
import sys, os, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "observables"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
import warnings; warnings.filterwarnings("ignore")
from intervention import InterventionAdapter, GUARDRAIL_PPL_FRAC
from geometry import content_token_mask
from run_stage4_pathB import MODELS, MAX_TOKENS, NFIX, content_geom, bootci
from build_prompts import load_prompts

RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "results")

# max in-guardrail suppression per model (feasible handle; origins = formation layers)
SUPPRESS = {
    "gpt2medium": dict(mode="window", origin=4, w=5, dose=0.0),
    "pythia14b":  dict(mode="single", origin=4, dose=0.5),
    "Llama321B":  dict(mode="single", origin=2, dose=0.7),
    "Llama318B":  dict(mode="single", origin=2, dose=0.6),
    "Qwen38B":    dict(mode="single", origin=7, dose=0.6),
}


def run_model(cfg, N, device, dtype):
    sp = SUPPRESS[cfg["tag"]]
    ad = InterventionAdapter(cfg["name"], cfg["family"], cfg["dims"], sp["origin"], device=device, dtype=dtype)
    ad.max_ctx = min(ad.max_ctx, MAX_TOKENS)
    nL = cfg["n_layers"]; layers = list(range(nL + 1))
    prompts = load_prompts(["prose"])["prose"][:N]

    # baseline (dose 1): per-prompt content geom at all layers + ppl
    ad.set_dose(1.0); ad.set_ablate_once_at(sp["origin"])   # config irrelevant at dose 1
    base = {L: [] for L in layers}; base_ppl = []
    for p in prompts:
        res, ppl, _ = ad.forward_all(p); base_ppl.append(ppl)
        for L in layers:
            base[L].append(content_geom(res, L))

    # suppressed: apply the feasible handle at the model's max in-guardrail setting
    if sp["mode"] == "window":
        ad.set_window(sp["w"])
    else:
        ad.set_ablate_once_at(sp["origin"])
    ad.set_dose(sp["dose"])
    supp = {L: [] for L in layers}; supp_ppl = []
    for p in prompts:
        res, ppl, _ = ad.forward_all(p); supp_ppl.append(ppl)
        for L in layers:
            supp[L].append(content_geom(res, L))
    ad.close()

    bp = float(np.mean(base_ppl)); spp = float(np.mean(supp_ppl))
    prof = {}
    for L in layers:
        dK = [s["K"] - b["K"] for s, b in zip(supp[L], base[L]) if s and b]
        dE = [s["E_dir"] - b["E_dir"] for s, b in zip(supp[L], base[L]) if s and b]
        baseK = [b["K"] for b in base[L] if b]
        prof[L] = dict(dK=bootci(dK, seed=L), dE_dir=bootci(dE, seed=100 + L),
                       base_K=float(np.mean(baseK)) if baseK else None)
    return dict(model=cfg["name"], tag=cfg["tag"], suppress=sp, n_prompts=N,
                base_ppl=bp, supp_ppl=spp, ppl_incr=(spp - bp) / bp,
                in_guardrail=bool((spp - bp) / bp <= GUARDRAIL_PPL_FRAC),
                origin=sp["origin"], n_layers=nL, dK_by_layer=prof)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--models", default="all")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    tags = [m["tag"] for m in MODELS] if args.models == "all" else args.models.split(",")
    for cfg in MODELS:
        if cfg["tag"] not in tags:
            continue
        path = os.path.join(RESULTS, f"stage4_depthread_{cfg['tag']}_v001.json")
        if os.path.exists(path):
            print(f"[skip] {cfg['tag']}"); continue
        print(f"[run] {cfg['tag']}  suppress={SUPPRESS[cfg['tag']]}", flush=True)
        r = run_model(cfg, args.n, args.device, dtype)
        with open(path, "w") as f:
            json.dump(r, f, indent=2)
        # summary: most-negative dK across layers, and the layer where it occurs
        prof = r["dK_by_layer"]
        best = min(prof, key=lambda L: (prof[L]["dK"]["mean"] if prof[L]["dK"]["mean"] is not None else 0))
        bm = prof[best]["dK"]
        print(f"  saved {path}  ppl_incr={r['ppl_incr']*100:+.1f}% ({'IN' if r['in_guardrail'] else 'OUT'})")
        print(f"  peak release: dK={bm['mean']:+.2f} [{bm['lo']:+.2f},{bm['hi']:+.2f}] at L{best} "
              f"(origin+1 was L{r['origin']+1})")


if __name__ == "__main__":
    main()
