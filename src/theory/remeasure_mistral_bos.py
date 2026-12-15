"""Re-measure: Mistral-7B sink identification + R1 profile WITH BOS insertion.

The no-BOS run (results/stage6_regen_mistral7B_v001.json) tokenized with add_special_tokens=False, and Mistral's measured 'sink'
was anomalous: peak outlier RMS 12.9 (vs 320-5519 for the other RMSNorm models) with spurious post-jump
R1 hits. Mistral's massive activation is expected to live on the BOS token. This script re-runs the
exact same pipeline (outlier_dims_at_ME -> scan_model -> regen_metrics) with BOS force-inserted via a
tokenizer patch, and compares against the stored no-BOS artifact.

Writes results/mistral_bos_remeasure_v001.json.
Usage: python3 src/theory/remeasure_mistral_bos.py --device cuda:0
"""
import sys, os, json, argparse
import numpy as np, torch
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "interventions"))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
sys.path.insert(0, os.path.join(HERE, "..", "data"))
import warnings; warnings.filterwarnings("ignore")

# ---- force BOS in BOTH adapters (class-level patch, before any instantiation) ----
import adapters as _adapters
import intervention as _intervention

_orig_res = _adapters.ResidualStreamAdapter.residuals
def _res_bos(self, text, add_special_tokens=True):
    return _orig_res(self, text, add_special_tokens=True)
_adapters.ResidualStreamAdapter.residuals = _res_bos

_orig_ids = _intervention.InterventionAdapter._ids
def _ids_bos(self, text):
    return self.tok(text, return_tensors="pt", add_special_tokens=True,
                    truncation=True, max_length=self.max_ctx).input_ids.to(self.device)
_intervention.InterventionAdapter._ids = _ids_bos

from adapters import ResidualStreamAdapter
from depth_profiles import outlier_dims_at_ME
from diag_ignition_scan import scan_model
from run_stage6_regen import regen_metrics
from build_prompts import load_prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    name, family, tag = "mistralai/Mistral-7B-v0.1", "mistral", "mistral7B"
    prompts = load_prompts(["prose"])["prose"][:24]

    print("[bos-remeasure] identifying outlier dims WITH BOS ...", flush=True)
    rd = ResidualStreamAdapter(name, family=family, device=a.device, dtype=torch.bfloat16)
    nL = rd.n_layers
    me, dims = outlier_dims_at_ME(rd, prompts[:16])
    del rd
    torch.cuda.empty_cache() if a.device.startswith("cuda") else None
    print(f"  ME layer={me}  dims={dims}", flush=True)

    print("[bos-remeasure] R1 scan WITH BOS ...", flush=True)
    scfg = dict(tag=tag, name=name, family=family, dims=dims, origin=me, n_layers=nL)
    sc = scan_model(scfg, prompts, a.device, torch.bfloat16)
    base = {int(k): v for k, v in sc["baseline_sink_rms"].items()}
    R1 = {int(k): v for k, v in sc["R1_by_layer"].items()}
    m = regen_metrics(R1, base, nL)

    old = json.load(open(os.path.join(HERE, "..", "..", "results", "stage6_regen_mistral7B_v001.json")))
    oldbase = {int(k): v for k, v in old["baseline_sink_rms"].items()}
    out = dict(
        tag=tag, mode="with_BOS", ME_layer=int(me), outlier_dims=[int(d) for d in dims],
        n_layers=nL, baseline_sink_rms=sc["baseline_sink_rms"], R1_by_layer=sc["R1_by_layer"], **m,
        comparison=dict(
            old_no_bos_peak=float(max(oldbase.values())), new_with_bos_peak=float(max(base.values())),
            old_width=old.get("width"), new_width=m["width"], new_cls=m["cls"],
        ),
    )
    outp = os.path.join(HERE, "..", "..", "results", "mistral_bos_remeasure_v001.json")
    json.dump(out, open(outp, "w"), indent=2)
    print(f"wrote {outp}", flush=True)
    mx = max(base.values())
    j = next(L for L in sorted(base) if base[L] >= 0.5 * mx)
    print(f"\npeak sinkRMS: no-BOS {max(oldbase.values()):.1f}  ->  with-BOS {mx:.1f}")
    print(f"width (operational rule): {m['width']}  cls={m['cls']}  formation={m['formation']}  jump(50%)={j}")
    print("R1 around jump:", {L: round(R1[L], 2) for L in range(max(1, j - 2), min(nL - 1, j + 4))})
    post = [round(R1[L], 3) for L in range(j, min(nL - 1, j + 6))]
    print(f"post-jump R1 [j..j+5]: {post}")


if __name__ == "__main__":
    main()
