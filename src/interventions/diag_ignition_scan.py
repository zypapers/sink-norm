"""IGNITION-LAYER scan (peak vs ignition).

The depth-profile ME_layer = argmax over depth of outlier dominance = the PEAK layer. For the pinning-field
INTERVENTION we want the IGNITION layer — where the sink is actively generated (ablate once -> it
regenerates in one block, R_1~1). These coincide for early-peak models (GPT-2 L4) but diverge for
late-peak models (Pythia peak L21). This scan measures, per model and per depth L:
  R_1(L) = sink_rms_ablated_once_at_L(L+1) / baseline_sink_rms(L+1)   (one-block restoration)
  baseline sink_rms(L)                                                (where the sink is large)
Ignition layer := lowest L with R_1(L) >= 0.5 AND baseline sink already substantial (>= 5x its L0).
This is diagnostic only (does not change any definition); it informs the choice of the
intervention origin. GPU; ~n_layers x N_probe forwards per model. N_probe default 24, prose.
"""
import sys, os, json, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import warnings; warnings.filterwarnings("ignore")
from intervention import InterventionAdapter
from build_prompts import load_prompts
from run_stage4_pathB import MODELS, MAX_TOKENS

RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "results")


def scan_model(cfg, prompts, device, dtype):
    ad = InterventionAdapter(cfg["name"], cfg["family"], cfg["dims"], cfg["origin"], device=device, dtype=dtype)
    ad.max_ctx = min(ad.max_ctx, MAX_TOKENS)
    dims, nL = cfg["dims"], cfg["n_layers"]
    # baseline sink rms per layer
    ad.set_dose(1.0)
    base = {L: [] for L in range(nL + 1)}
    for p in prompts:
        res, _ = ad.residuals(p)
        for L in range(nL + 1):
            base[L].append(float(np.sqrt(np.mean(res[L][0, dims] ** 2))))
    base = {L: float(np.mean(v)) for L, v in base.items()}
    # R_1(L): ablate once at L (>=1), read L+1
    R1 = {}
    for L in range(1, nL):
        ad.set_dose(0.0); ad.set_ablate_once_at(L)
        fr = []
        for p in prompts:
            res, _ = ad.residuals(p)
            b = base[L + 1]
            fr.append(float(np.sqrt(np.mean(res[L + 1][0, dims] ** 2))) / b if b else np.nan)
        R1[L] = float(np.nanmean(fr))
    ad.close()
    # ignition = lowest L with R_1>=0.5 and baseline sink already >=5x its L0 value
    s0 = max(base[0], 1e-6)
    ignition = next((L for L in range(1, nL) if R1[L] >= 0.5 and base[L] >= 5 * s0), None)
    peak = max(range(nL + 1), key=lambda L: base[L])
    return dict(model=cfg["name"], tag=cfg["tag"], n_layers=nL, me_peak_layer=cfg["origin"],
                ignition_layer=ignition, sink_argmax_layer=int(peak),
                baseline_sink_rms={int(L): base[L] for L in base},
                R1_by_layer={int(L): R1[L] for L in R1})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--models", default="all")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    tags = [m["tag"] for m in MODELS] if args.models == "all" else args.models.split(",")
    prompts = load_prompts(["prose"])["prose"][:args.n]
    allout = {}
    for cfg in MODELS:
        if cfg["tag"] not in tags:
            continue
        print(f"[ignition] {cfg['tag']} (ME/peak-origin L{cfg['origin']}) ...", flush=True)
        r = scan_model(cfg, prompts, args.device, dtype)
        allout[cfg["tag"]] = r
        # compact R_1 profile print
        prof = " ".join(f"{L}:{r['R1_by_layer'][L]:.2f}" for L in sorted(r["R1_by_layer"]))
        print(f"  ignition_L={r['ignition_layer']}  sink_argmax_L={r['sink_argmax_layer']}  "
              f"ME/peak_L={r['me_peak_layer']}")
        print(f"  R_1(L): {prof}")
    path = os.path.join(RESULTS, "stage4_ignition_scan_v001.json")
    with open(path, "w") as f:
        json.dump(allout, f, indent=2)
    print(f"\nsaved {path}")
    print("\nSUMMARY (ignition vs peak):")
    for tag, r in allout.items():
        note = "peak≈ignition" if r["ignition_layer"] is not None and abs((r["ignition_layer"] or 0) - r["me_peak_layer"]) <= 2 else "PEAK != IGNITION -> window test needs ignition origin"
        print(f"  {tag:12s} ignition_L={str(r['ignition_layer']):>4}  peak/ME_L={r['me_peak_layer']:>3}  -> {note}")


if __name__ == "__main__":
    main()
