"""Dose-response at a single origin layer.

The intervention scales the sink's massive-activation dims at one origin layer by each dose in DOSES
(1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.35, 0.2, 0.1, 0.0). The path-B window sweep used only dose=0 (full
ablation) over a window; this probe sweeps the dose at a single-origin-layer scaling (w=1). The origin
is the depth-profile ME layer by default; --formation uses the formation layer from the ignition scan.
Question: is there a graded content-geometry release at doses whose ppl
increase is still inside the <=10% guardrail? Per model, per domain, >=200 prompts, bootstrap CI.

Also runs an all-layers-from-origin dose sweep as the contrast (the maximal intervention).
Saves results/stage4_dose_<tag>_v001.json. Resumable. GPU; --smoke for gpt2/CPU/N=16.
"""
import sys, os, json, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "observables"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
import warnings; warnings.filterwarnings("ignore")
from intervention import InterventionAdapter, GUARDRAIL_PPL_FRAC
from geometry import cluster_count, directional_energy, content_token_mask
from depth_profiles import pr_fast
from build_prompts import load_prompts
from run_stage4_pathB import MODELS, MAX_TOKENS, NFIX, N_BOOT, content_geom, sink_rms, bootci

RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "results")
DOSES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.35, 0.2, 0.1, 0.0)


def dose_sweep(ad, prompts, origin, dims, mode):
    """mode='single' -> scale only origin layer (w=1); 'all' -> all layers from origin.
    Returns per-dose ppl + paired content-geom deltas vs dose=1 at read layer origin+1."""
    Lread = origin + 1
    if mode == "single":
        ad.set_ablate_once_at(origin)
    else:
        ad.set_window(ad.n_layers_total - origin + 1) if hasattr(ad, "n_layers_total") else ad.set_window(999)
    # baseline geom per prompt (dose 1)
    ad.set_dose(1.0)
    base = []
    base_ppl = []
    for p in prompts:
        res, ppl, _ = ad.forward_all(p)
        base_ppl.append(ppl); base.append(content_geom(res, Lread))
    bp = float(np.mean(base_ppl))
    rows = []
    for d in DOSES:
        ad.set_dose(d)
        ppl = []; dK = []; dE = []
        for i, p in enumerate(prompts):
            res, pp, _ = ad.forward_all(p)
            ppl.append(pp)
            g = content_geom(res, Lread); b = base[i]
            if g and b:
                dK.append(g["K"] - b["K"]); dE.append(g["E_dir"] - b["E_dir"])
        incr = (float(np.mean(ppl)) - bp) / bp
        rows.append(dict(dose=d, ppl=float(np.mean(ppl)), ppl_incr=incr,
                         in_guardrail=bool(incr <= GUARDRAIL_PPL_FRAC),
                         dK=bootci(dK, seed=int(d * 100)), dE_dir=bootci(dE, seed=int(d * 100) + 1)))
    return dict(read_L=Lread, base_ppl=bp, rows=rows)


def run_model(cfg, N, domains, device, dtype, single_only=False):
    ad = InterventionAdapter(cfg["name"], cfg["family"], cfg["dims"], cfg["origin"], device=device, dtype=dtype)
    ad.max_ctx = min(ad.max_ctx, MAX_TOKENS)
    ad.n_layers_total = cfg["n_layers"]
    out = dict(model=cfg["name"], tag=cfg["tag"], origin=cfg["origin"], n_layers=cfg["n_layers"],
               sink_dims=cfg["dims"], doses=list(DOSES), guardrail_ppl_frac=GUARDRAIL_PPL_FRAC,
               max_tokens=ad.max_ctx, domains={})
    for dom in domains:
        prompts = load_prompts([dom])[dom][:N]
        rec = dict(single_origin=dose_sweep(ad, prompts, cfg["origin"], cfg["dims"], "single"))
        if not single_only:
            rec["all_from_origin"] = dose_sweep(ad, prompts, cfg["origin"], cfg["dims"], "all")
        out["domains"][dom] = rec
    ad.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--domains", default="prose,code,technical")
    ap.add_argument("--models", default="all")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--formation", action="store_true",
                    help="use the data-driven formation layer (from ignition scan) as origin, not the depth-profile ME layer")
    ap.add_argument("--single-only", dest="single_only", action="store_true",
                    help="only the single-origin dose sweep (skip all_from_origin) — the decisive/fast slice")
    args = ap.parse_args()
    if args.smoke:
        args.n, args.domains, args.models, args.device = 16, "prose", "gpt2medium", "cpu"
    domains = args.domains.split(",")
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    tags = [m["tag"] for m in MODELS] if args.models == "all" else args.models.split(",")
    sfx = ("_form" if args.formation else "") + ("_smoke" if args.smoke else "")
    forms = {}
    if args.formation:
        scan = json.load(open(os.path.join(RESULTS, "stage4_ignition_scan_v001.json")))
        for tag, r in scan.items():
            base = {int(k): v for k, v in r["baseline_sink_rms"].items()}; mx = max(base.values())
            forms[tag] = next((L for L in sorted(base) if L >= 1 and base[L] >= 0.3 * mx), r["me_peak_layer"])
    for cfg in MODELS:
        if cfg["tag"] not in tags:
            continue
        if args.formation:
            cfg = dict(cfg); cfg["origin"] = forms[cfg["tag"]]
        path = os.path.join(RESULTS, f"stage4_dose{sfx}_{cfg['tag']}_v001.json")
        if os.path.exists(path) and not args.smoke:
            print(f"[skip] {cfg['tag']}"); continue
        print(f"[run] {cfg['tag']} N={args.n} domains={domains} device={args.device} single_only={args.single_only}", flush=True)
        res = run_model(cfg, args.n, domains, args.device, dtype, single_only=args.single_only)
        with open(path, "w") as f:
            json.dump(res, f, indent=2)
        s = res["domains"][domains[0]]["single_origin"]
        ing = [r for r in s["rows"] if r["in_guardrail"]]
        lo = min(ing, key=lambda r: r["dose"]) if ing else None
        print(f"  saved {path}")
        print(f"  single-origin: max in-guardrail suppression dose={lo['dose'] if lo else None} "
              f"-> dK={lo['dK']['mean'] if lo else None} "
              f"CI=[{lo['dK']['lo'] if lo else None},{lo['dK']['hi'] if lo else None}]")


if __name__ == "__main__":
    main()
