"""Sensitivity of the restoration width and the formed-sink census to the size k of the
outlier set O. Same pipeline as the census: outlier_dims_at_ME (16 prose prompts, ranking extended to 8), then
diag_ignition_scan.scan_model (24 prompts, 256 tokens, bf16, position 0) with O = top-k for k in {1,2,3,8};
k=4 is the published setting. Re-selection reproduces the saved four coordinates in 12 of 13 models
(for GPT-J it ranks coordinate 3563 fourth, where the saved set has 359; the paper uses the saved sets).
Mistral and Gemma-2 use BOS; the other models do not.
Writes results/rebuttal_outlier_k_<tag>_v001.json.
"""
import argparse, json, os, sys
import torch
import warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("../interventions", "../models", "../data", "../analysis"):
    sys.path.insert(0, os.path.join(HERE, sub))
import adapters as _adapters
import intervention as _intervention

BOS = {"on": False}
_orig_res = _adapters.ResidualStreamAdapter.residuals
_adapters.ResidualStreamAdapter.residuals = lambda self, text, add_special_tokens=False: _orig_res(self, text, BOS["on"])
_intervention.InterventionAdapter._ids = lambda self, text: self.tok(
    text, return_tensors="pt", add_special_tokens=BOS["on"], truncation=True, max_length=self.max_ctx).input_ids.to(self.device)

from adapters import ResidualStreamAdapter
from depth_profiles import outlier_dims_at_ME
from diag_ignition_scan import scan_model
from run_stage6_regen import regen_metrics
from build_prompts import load_prompts
from rebuttal_partial_ablation import MODELS, model_cfg

R = os.path.join(HERE, "..", "..", "results")
KS = (1, 2, 3, 8)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    prompts = load_prompts(["prose"])["prose"][:24]
    for tag in a.models.split(","):
        out_path = os.path.join(R, f"rebuttal_outlier_k_{tag}_v001.json")
        assert not os.path.exists(out_path), f"{out_path} exists; bump version"
        name, family, norm, bos = MODELS[tag]
        BOS["on"] = bos
        saved_dims, saved_j = model_cfg(tag)
        rd = ResidualStreamAdapter(name, family=family, device=a.device, dtype=torch.bfloat16)
        nL = rd.n_layers
        me, top8 = outlier_dims_at_ME(rd, prompts[:16], k_max=8)
        rd.close() if hasattr(rd, "close") else None
        del rd; torch.cuda.empty_cache()
        out = dict(tag=tag, norm=norm, bos=bos, ME_layer=me, top8=top8, saved_dims=saved_dims,
                   top4_matches_saved=sorted(top8[:4]) == sorted(saved_dims), per_k={})
        for k in KS:
            sc = scan_model(dict(tag=tag, name=name, family=family, dims=top8[:k], origin=me, n_layers=nL), prompts, a.device, torch.bfloat16)
            base = {int(x): v for x, v in sc["baseline_sink_rms"].items()}
            R1 = {int(x): v for x, v in sc["R1_by_layer"].items()}
            m = regen_metrics(R1, base, nL)
            peak = max(base.values()); j = min(L for L in base if base[L] >= 0.5 * peak)
            cen = max(R1.get(j, 0.0), R1.get(j + 1, 0.0)) if j + 1 <= nL - 2 else None
            out["per_k"][k] = dict(dims=top8[:k], width=m["width"], cls=m["cls"], formation=m["formation"], jump_j=j,
                                   census_maxR1_j_jplus1=cen, R1_by_layer=sc["R1_by_layer"], baseline_sink_rms=sc["baseline_sink_rms"])
            print(f"{tag} k={k}: width={m['width']} cls={m['cls']} j={j} census={cen}", flush=True)
        json.dump(out, open(out_path, "w"), indent=1)
        print(f"{tag}: top4 matches saved dims = {out['top4_matches_saved']}  saved {os.path.basename(out_path)}", flush=True)
