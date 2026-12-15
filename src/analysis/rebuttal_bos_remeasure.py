"""Re-measure a model WITH BOS inserted (the Mistral BOS re-measure, src/theory/remeasure_mistral_bos.py,
generalized). Same pipeline (outlier_dims_at_ME -> scan_model -> regen_metrics), plus baseline perplexity with and
without BOS on the fragility prompt set (16 prose prompts, 256 tokens). Writes results/rebuttal_bos_<tag>_v001.json.
Usage: python3 src/analysis/rebuttal_bos_remeasure.py --tag gemma2_2B
"""
import argparse, json, os, sys
import numpy as np, torch
import warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("../interventions", "../models", "../data", "../analysis"):
    sys.path.insert(0, os.path.join(HERE, sub))
import adapters as _adapters
import intervention as _intervention

BOS = {"on": True}
_orig_res = _adapters.ResidualStreamAdapter.residuals
_adapters.ResidualStreamAdapter.residuals = lambda self, text, add_special_tokens=True: _orig_res(self, text, BOS["on"])


def _ids(self, text):
    return self.tok(text, return_tensors="pt", add_special_tokens=BOS["on"], truncation=True,
                    max_length=self.max_ctx).input_ids.to(self.device)
_intervention.InterventionAdapter._ids = _ids

from adapters import ResidualStreamAdapter
from intervention import InterventionAdapter
from depth_profiles import outlier_dims_at_ME
from diag_ignition_scan import scan_model
from run_stage6_regen import regen_metrics
from build_prompts import load_prompts

R = os.path.join(HERE, "..", "..", "results")
NAMES = {"gemma2_2B": ("google/gemma-2-2b", "gemma2"), "Llama321B": ("meta-llama/Llama-3.2-1B", "llama"),
         "Llama318B": ("meta-llama/Llama-3.1-8B", "llama"), "opt13B": ("facebook/opt-1.3b", "opt")}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    name, family = NAMES[a.tag]
    out_path = os.path.join(R, f"rebuttal_bos_{a.tag}_v001.json")
    assert not os.path.exists(out_path), f"{out_path} exists; bump version"
    prompts = load_prompts(["prose"])["prose"][:24]
    rd = ResidualStreamAdapter(name, family=family, device=a.device, dtype=torch.bfloat16)
    nL = rd.n_layers
    me, dims = outlier_dims_at_ME(rd, prompts[:16])
    del rd; torch.cuda.empty_cache()
    sc = scan_model(dict(tag=a.tag, name=name, family=family, dims=dims, origin=me, n_layers=nL), prompts, a.device, torch.bfloat16)
    base = {int(k): v for k, v in sc["baseline_sink_rms"].items()}
    R1 = {int(k): v for k, v in sc["R1_by_layer"].items()}
    m = regen_metrics(R1, base, nL)
    peak = max(base.values())
    j = min(L for L in base if base[L] >= 0.5 * peak)
    ad = InterventionAdapter(name, family, dims, me, device=a.device, dtype=torch.bfloat16)
    ad.max_ctx = min(ad.max_ctx, 256)
    ppl = {}
    for on in (True, False):
        BOS["on"] = on
        ppl["with_bos" if on else "no_bos"] = float(np.mean([ad.perplexity(p) for p in prompts[:16]]))
    ad.close()
    p6 = os.path.join(R, f"stage6_regen_{a.tag}_v001.json")
    old = json.load(open(p6)) if os.path.exists(p6) else dict(json.load(open(os.path.join(R, "stage4_ignition_scan_v001.json")))[a.tag], outlier_dims=None, formation=None)
    out = dict(tag=a.tag, model=name, mode="with_BOS", ME_layer=int(me), outlier_dims=[int(d) for d in dims], n_layers=nL,
               baseline_sink_rms=sc["baseline_sink_rms"], R1_by_layer=sc["R1_by_layer"], **m, jump_j=j, peak=peak,
               census_maxR1_j_jplus1=(max(R1.get(j, 0.0), R1.get(j + 1, 0.0)) if j + 1 <= nL - 2 else None),
               base_ppl_16prose=ppl,
               comparison=dict(no_bos_peak=max(old["baseline_sink_rms"].values()), no_bos_formation=old["formation"],
                               no_bos_dims=old["outlier_dims"]))
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"{a.tag} WITH BOS: peak={peak:.1f} (no-BOS {out['comparison']['no_bos_peak']:.1f}) formation={m['formation']} "
          f"(no-BOS {old['formation']}) j={j} width={m['width']} cls={m['cls']} census={out['census_maxR1_j_jplus1']}")
    print("  ppl:", ppl)
    print("  R1 near j:", {L: round(R1[L], 3) for L in range(max(1, j - 3), min(nL - 1, j + 5))})
    print("  base/peak:", {L: round(base[L] / peak, 3) for L in sorted(base)})
