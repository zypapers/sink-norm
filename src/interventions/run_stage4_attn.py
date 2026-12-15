"""ATTENTION-level sink-suppression dose sweep (the cross-model pinning test that avoids
the RMSNorm normalization-anchor confound of residual-zeroing).

Per model, at min_layer = formation origin, sweep the attention-to-sink dose {1..0}. At each dose:
perplexity (<=10% guardrail) + paired content-geometry delta dK(L) at EVERY layer vs dose=1.
Reports the max in-guardrail dose and the depth-resolved release there. N=200 prose, bootstrap CI.
Saves results/stage4_attn_<tag>_v001.json. --smoke: gpt2/CPU/N=12.
"""
import sys, os, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "observables"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
import warnings; warnings.filterwarnings("ignore")
from attn_intervention import AttentionSinkAdapter
from run_stage4_pathB import MODELS, MAX_TOKENS, content_geom, bootci
from build_prompts import load_prompts
from intervention import GUARDRAIL_PPL_FRAC

RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "results")
DOSES = (1.0, 0.8, 0.6, 0.4, 0.25, 0.1, 0.0)


def formation_origin(tag):
    scan = json.load(open(os.path.join(RESULTS, "stage4_ignition_scan_v001.json")))[tag]
    base = {int(k): v for k, v in scan["baseline_sink_rms"].items()}; mx = max(base.values())
    return next((L for L in sorted(base) if L >= 1 and base[L] >= 0.3 * mx), scan["me_peak_layer"])


def run_model(cfg, N, device, dtype):
    origin = formation_origin(cfg["tag"])
    ad = AttentionSinkAdapter(cfg["name"], cfg["family"], sink_token=0, origin=origin, device=device, dtype=dtype)
    ad.max_ctx = min(ad.max_ctx, MAX_TOKENS)
    nL = cfg["n_layers"]; layers = list(range(nL + 1))
    prompts = load_prompts(["prose"])["prose"][:N]

    ad.set_dose(1.0)
    base = {L: [] for L in layers}; base_ppl = []
    for p in prompts:
        res, ppl, _ = ad.forward_all(p); base_ppl.append(ppl)
        for L in layers:
            base[L].append(content_geom(res, L))
    bp = float(np.mean(base_ppl))

    doses = {}
    for d in DOSES:
        if d == 1.0:
            continue
        ad.set_dose(d)
        supp = {L: [] for L in layers}; ppl = []
        for p in prompts:
            res, pp, _ = ad.forward_all(p); ppl.append(pp)
            for L in layers:
                supp[L].append(content_geom(res, L))
        incr = (float(np.mean(ppl)) - bp) / bp
        prof = {}
        for L in layers:
            dK = [s["K"] - b["K"] for s, b in zip(supp[L], base[L]) if s and b]
            prof[L] = bootci(dK, seed=int(d * 100) + L)
        doses[d] = dict(ppl_incr=incr, in_guardrail=bool(incr <= GUARDRAIL_PPL_FRAC), dK_by_layer=prof)
    ad.close()
    return dict(model=cfg["name"], tag=cfg["tag"], origin=origin, n_layers=nL, base_ppl=bp,
                guardrail_ppl_frac=GUARDRAIL_PPL_FRAC, doses={str(k): v for k, v in doses.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--models", default="all")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.smoke:
        args.n, args.models, args.device = 12, "gpt2medium", "cpu"
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    tags = [m["tag"] for m in MODELS] if args.models == "all" else args.models.split(",")
    for cfg in MODELS:
        if cfg["tag"] not in tags:
            continue
        path = os.path.join(RESULTS, f"stage4_attn{'_smoke' if args.smoke else ''}_{cfg['tag']}_v001.json")
        if os.path.exists(path) and not args.smoke:
            print(f"[skip] {cfg['tag']}"); continue
        print(f"[run] {cfg['tag']} origin(formation)=L{formation_origin(cfg['tag'])} N={args.n}", flush=True)
        r = run_model(cfg, args.n, args.device, dtype)
        with open(path, "w") as f:
            json.dump(r, f, indent=2)
        ing = [float(d) for d, v in r["doses"].items() if v["in_guardrail"]]
        dstar = min(ing) if ing else None
        peak = None
        if dstar is not None:
            prof = r["doses"][str(dstar)]["dK_by_layer"]
            bL = min(prof, key=lambda L: prof[L]["mean"] if prof[L]["mean"] is not None else 0)
            peak = (bL, prof[bL])
        print(f"  saved {path}")
        if peak:
            print(f"  max in-guardrail dose={dstar} (attn-to-sink kept {dstar}) -> peak release dK="
                  f"{peak[1]['mean']:+.2f} [{peak[1]['lo']:+.2f},{peak[1]['hi']:+.2f}] at L{peak[0]}")
        else:
            print(f"  no in-guardrail dose (even mild attn-suppression breaks guardrail)")


if __name__ == "__main__":
    main()
