"""OLMo-1 through the width pipeline (run_stage6_regen.run_one, unchanged),
plus jump layer j and the formed-sink census max R1(j, j+1)."""
import argparse, json, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("../interventions", "../models", "../data", "../analysis"):
    sys.path.insert(0, os.path.join(HERE, sub))
from run_stage6_regen import run_one
from build_prompts import load_prompts

R = os.path.join(HERE, "..", "..", "results")
CFG = {"olmo1B": "allenai/OLMo-1B-hf", "olmo7B": "allenai/OLMo-7B-hf"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="olmo1B,olmo7B")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    prompts = load_prompts(["prose"])["prose"][:24]
    for tag in a.models.split(","):
        out_path = os.path.join(R, f"rebuttal_olmo_regen_{tag}_v001.json")
        assert not os.path.exists(out_path), f"{out_path} exists; bump version"
        cfg = dict(tag=tag, name=CFG[tag], family="olmo", norm="LayerNorm(non-parametric)", pe="RoPE", pred="WIDE")
        r = run_one(cfg, prompts, a.device, torch.bfloat16)
        base = {int(k): v for k, v in r["baseline_sink_rms"].items()}
        R1 = {int(k): v for k, v in r["R1_by_layer"].items()}
        peak = max(base.values())
        j = min(L for L in base if base[L] >= 0.5 * peak)
        r.update(jump_j=j, peak=peak, census_maxR1_j_jplus1=max(R1.get(j, 0.0), R1.get(j + 1, 0.0)))
        json.dump(r, open(out_path, "w"), indent=1)
        print(f"{tag}: sink_exists={r['sink_exists']} peak={peak:.1f} formation={r['formation']} j={j} "
              f"width={r['width']} cls={r['cls']} census={r['census_maxR1_j_jplus1']:.4f}")
        print("  R1:", {L: round(v, 3) for L, v in sorted(R1.items()) if L <= j + 4})
        print("  base/peak:", {L: round(v / peak, 3) for L, v in sorted(base.items()) if L <= j + 2})
