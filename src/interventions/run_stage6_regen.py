"""Family sweep for the predicted regen-zone width by norm scheme.

Per model: identify sink outlier dims + ME layer (outlier_dims_at_ME), run the ignition R_1(L) scan,
compute the regen-zone width + class (WIDE>=3 / NARROW<=2) per the operational definition, and
the applicability gate (sink exists: peak baseline sink_rms >= 5x L0). Saves results/stage6_regen_<tag>.json.
Each class is scored against the predicted class (pred). --models to subset. Resumable (skips existing).
"""
import sys, os, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "models"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import warnings; warnings.filterwarnings("ignore")
from adapters import ResidualStreamAdapter
from depth_profiles import outlier_dims_at_ME
from diag_ignition_scan import scan_model
from build_prompts import load_prompts
from run_stage4_pathB import MAX_TOKENS

RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "results")

# extended family set with predicted classes. norm+pe+era metadata for the phase diagram.
S6 = [
    dict(tag="gptneo13B",  name="EleutherAI/gpt-neo-1.3B", family="gpt_neo", norm="LayerNorm", pe="learned", pred="WIDE"),
    dict(tag="gptj6B",     name="EleutherAI/gpt-j-6b",     family="gptj",    norm="LayerNorm", pe="RoPE",    pred="WIDE"),  # KEY decorrelator
    dict(tag="opt13B",     name="facebook/opt-1.3b",       family="opt",     norm="LayerNorm", pe="learned", pred="WIDE"),
    dict(tag="bloom17B",   name="bigscience/bloom-1b7",    family="bloom",   norm="LayerNorm", pe="ALiBi",   pred="WIDE"),
    dict(tag="mistral7B",  name="mistralai/Mistral-7B-v0.1", family="mistral", norm="RMSNorm", pe="RoPE",    pred="NARROW"),
    dict(tag="gemma2_2B",  name="google/gemma-2-2b",       family="gemma2",  norm="RMSNorm+sandwich", pe="RoPE", pred="NARROW"),
    dict(tag="olmo2_7B",   name="allenai/OLMo-2-1124-7B",  family="olmo2",   norm="RMSNorm-postnorm", pe="RoPE", pred="NARROW"),
    # --- robustness extension (predictions follow from the norm-scheme rule) ---
    dict(tag="falcon7B",   name="tiiuae/falcon-7b",        family="falcon",  norm="LayerNorm(parallel)", pe="RoPE", pred="WIDE"),  # LN+RoPE+parallel: settle GPT-J
    dict(tag="phi2",       name="microsoft/phi-2",         family="phi",     norm="LayerNorm", pe="RoPE-partial", pred="WIDE"),    # newer LN (2023): decorrelate era
]


def regen_metrics(R1, base, nL):
    mx = max(base.values()); L0 = base.get(0, base[min(base)])
    form = next((L for L in sorted(base) if L >= 1 and base[L] >= 0.3 * mx), None)
    reg = [L for L in sorted(R1) if 1 <= L <= nL - 2 and R1[L] >= 0.5]     # regenerating, excl boundary
    # contiguous runs; width = run nearest the formation layer (operational def)
    runs = []
    if reg:
        cur = [reg[0]]
        for L in reg[1:]:
            if L == cur[-1] + 1:
                cur.append(L)
            else:
                runs.append(cur)
                cur = [L]
        runs.append(cur)
    width = len(min(runs, key=lambda r: min(abs(r[0] - form), abs(r[-1] - form)))) if (runs and form is not None) else 0
    sink_exists = mx >= 5 * max(L0, 1e-9)
    return dict(width=int(width), total_regen=len(reg), formation=form, sink_argmax=int(max(base, key=base.get)),
                regen_layers=reg, sink_exists=bool(sink_exists),
                cls=("WIDE" if width >= 3 else "NARROW") if sink_exists else "N/A")


def run_one(cfg, prompts, device, dtype):
    ad = ResidualStreamAdapter(cfg["name"], family=cfg["family"], device=device, dtype=dtype)
    ad.max_ctx = min(ad.max_ctx, MAX_TOKENS)
    me, dims = outlier_dims_at_ME(ad, prompts[:16])
    nL = ad.n_layers
    ad.close() if hasattr(ad, "close") else None
    scfg = dict(tag=cfg["tag"], name=cfg["name"], family=cfg["family"], dims=dims, origin=me, n_layers=nL)
    sc = scan_model(scfg, prompts[:24], device, dtype)     # baseline_sink_rms + R1_by_layer
    base = {int(k): v for k, v in sc["baseline_sink_rms"].items()}
    R1 = {int(k): v for k, v in sc["R1_by_layer"].items()}
    m = regen_metrics(R1, base, nL)
    return dict(model=cfg["name"], tag=cfg["tag"], family=cfg["family"], norm=cfg["norm"], pe=cfg["pe"],
                predicted=cfg["pred"], n_layers=nL, ME_layer=int(me), outlier_dims=[int(d) for d in dims],
                R1_by_layer=sc["R1_by_layer"], baseline_sink_rms=sc["baseline_sink_rms"], **m,
                HIT=bool(m["cls"] == cfg["pred"]) if m["cls"] != "N/A" else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    prompts = load_prompts(["prose"])["prose"][:24]
    tags = [m["tag"] for m in S6] if args.models == "all" else args.models.split(",")
    for cfg in S6:
        if cfg["tag"] not in tags:
            continue
        path = os.path.join(RESULTS, f"stage6_regen_{cfg['tag']}_v001.json")
        if os.path.exists(path):
            print(f"[skip] {cfg['tag']}"); continue
        print(f"[run] {cfg['tag']} ({cfg['norm']}, {cfg['pe']}) predicted {cfg['pred']}", flush=True)
        try:
            r = run_one(cfg, prompts, args.device, dtype)
        except Exception as e:
            print(f"  FAILED {cfg['tag']}: {type(e).__name__}: {str(e)[:200]}"); continue
        with open(path, "w") as f:
            json.dump(r, f, indent=2)
        print(f"  saved: width={r['width']} total_regen={r['total_regen']} class={r['cls']} "
              f"predicted={r['predicted']} -> {'HIT' if r['HIT'] else 'MISS' if r['HIT'] is not None else 'N/A'}  "
              f"(ME L{r['ME_layer']}, sink_exists={r['sink_exists']})")


if __name__ == "__main__":
    main()
