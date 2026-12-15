"""Check of c_O ~ 0 in Lemma 1 (zeroing O as a sink ablation): the ratio ||c_O|| / |M|.

Operational reading: at the input to the ablated block (jump layer j and j+1), the sink token is
h = c + sum_{p in O} M_p e_p. A 'sink-free token with the same content' is proxied by the OTHER
(non-sink) tokens in the prompt at the same layer: their coordinates on O are c_O.
|M| = L2 norm of the sink token's coordinates on O.  Ratio = ||c_O||_2 / |M| per non-sink token.
fp32 accumulation throughout.
"""
import torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "The history of science is full of instruments that outlived the theories they were built to test.",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[0]",
    "In thermodynamic equilibrium, the free energy of the system attains its minimum value subject to constraints.",
    "She walked along the river at dusk, counting the barges as they slid past the old iron bridge.",
]

CONFIGS = [
    dict(name="gpt2-medium", tag="gpt2medium", family="gpt2", j=4, dims=[268, 238, 580, 265]),
    dict(name="meta-llama/Llama-3.2-1B", tag="Llama321B", family="llama", j=2, dims=[400, 698, 2029, 1159]),
]

def residuals(model, family, ids):
    """Return list of residual-stream states: res[L] = input to block L (post-block-(L-1)), fp32."""
    outs = model(ids, output_hidden_states=True)
    # hidden_states[L] is the input to block L (0 = embeddings), len = n_layers+1
    return [h[0].float() for h in outs.hidden_states]

import json, os
OUT={"description":"||c_O||/|M| at census block inputs (Lemma proof bound), fp32, 4 prompts x {j,j+1}",
     "operational":"c_O = non-sink tokens' coords on the fixed outlier dims O; |M| = sink token L2 on O",
     "models":{}}
for cfg in CONFIGS:
    tok = AutoTokenizer.from_pretrained(cfg["name"])
    model = AutoModelForCausalLM.from_pretrained(cfg["name"], torch_dtype=torch.float32)
    model.eval()
    dims = torch.tensor(cfg["dims"])
    print(f"\n===== {cfg['tag']} (j={cfg['j']}, dims={cfg['dims']}) =====")
    for L in (cfg["j"], cfg["j"] + 1):
        meds, maxs, Ms = [], [], []
        for p in PROMPTS:
            enc = tok(p, return_tensors="pt")
            with torch.no_grad():
                res = residuals(model, cfg["family"], enc.input_ids)
            H = res[L]                          # [seq, d] input to block L
            hO = H[:, dims]                     # [seq, |O|]
            # locate sink token = argmax rms on O
            r = hO.pow(2).mean(dim=1).sqrt()
            s = int(r.argmax())
            M = float(hO[s].norm())             # |M| as L2 on O
            Mmax = float(hO[s].abs().max())
            others = torch.cat([hO[:s], hO[s+1:]], dim=0)
            ratios = (others.norm(dim=1) / M).numpy()
            meds.append(np.median(ratios)); maxs.append(ratios.max()); Ms.append((s, M, Mmax))
        print(f"  layer-input L{L}: sink pos/|M|_L2/|M|_max per prompt: {[(s, round(m,1), round(mm,1)) for s,m,mm in Ms]}")
        print(f"    ||c_O||/|M| : median-of-medians={np.median(meds):.4f}  worst-token max={max(maxs):.4f}")
        OUT["models"].setdefault(cfg["tag"],{"j":cfg["j"],"dims":cfg["dims"],"layers":{}})
        OUT["models"][cfg["tag"]]["layers"][str(L)]={"median":float(np.median(meds)),"max":float(max(maxs))}
    del model
p="results/lemma_cO_ratio_v001.json"
assert not os.path.exists(p), "never overwrite"
json.dump(OUT,open(p,"w"),indent=1)
print("saved",p)
