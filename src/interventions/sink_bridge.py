"""The sink<->massive-activation bridge. The paper's positive result measures
restoration of residual-stream MASSIVE ACTIVATIONS, while the title/framing is about ATTENTION SINKS.
This legacy run (tokenizer-default special-token handling) checks whether the two occupy the same
position, per model, on the 5 core models + OLMo-2. Coincidence does not establish that rebuilding the
massive activation restores attention. The paper's aligned BOS policy is in camera_sink_bridge.py:

  (1) massive-activation token = argmax_t max_d |h_{t,d}| at the peak layer;
  (2) attention-sink token     = argmax_t (attention received by t, mean over heads, at mid-depth);
  (3) coincidence rate across prompts, and how often each is the first token;
  (4) does ablating the massive dims on that token reduce the attention it receives?
  (5) OLMo-2 specifically: is "no measurable sink" = no massive activation, no attention concentration, or both?

Forward passes only, eager attention (needed to read weights). >10 min over 6 models.
Writes results/sink_bridge_v001.json.

Usage:
  python3 src/interventions/sink_bridge.py --device cuda:0            # 5 core + OLMo-2
  python3 src/interventions/sink_bridge.py --device cuda:0 --smoke    # GPT-2 only
"""
import sys, os, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
import warnings; warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer
from build_prompts import load_prompts

MAX_TOKENS = 256
MODELS = [
    dict(tag="gpt2medium", name="gpt2-medium"),
    dict(tag="pythia14b",  name="EleutherAI/pythia-1.4b"),
    dict(tag="Llama321B",  name="meta-llama/Llama-3.2-1B"),
    dict(tag="Llama318B",  name="meta-llama/Llama-3.1-8B"),
    dict(tag="Qwen38B",    name="Qwen/Qwen3-8B"),
    dict(tag="olmo2_7B",   name="allenai/OLMo-2-1124-7B"),
]


def analyze_prompt(model, tok, text, device, ablate_dims=None, ablate_token=None):
    ids = tok(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS).input_ids.to(device)
    with torch.no_grad():
        out = model(ids, output_hidden_states=True, output_attentions=True, use_cache=False)
    hs = out.hidden_states                 # tuple (L+1) of [1,n,d]
    att = out.attentions                   # tuple (L) of [1,heads,n,n]
    n = ids.shape[1]
    # massive activation: peak layer = layer with the single largest |activation|; token = its argmax token
    peak_L = max(range(len(hs)), key=lambda L: hs[L][0].abs().max().item())
    H = hs[peak_L][0]                        # [n,d]
    tok_maxabs = H.abs().max(dim=1).values   # [n] per-token max |activation|
    mass_tok = int(tok_maxabs.argmax().item())
    mass_dims = H[mass_tok].abs().topk(min(4, H.shape[1])).indices.tolist()
    mass_ratio = float(tok_maxabs.max().item() / (tok_maxabs.median().item() + 1e-9))
    # attention received: mid-depth layer, mean over heads, column-sum (attention TO each token)
    midL = len(att) // 2
    A = att[midL][0].float().mean(dim=0)     # [n,n] mean over heads
    recv = A.sum(dim=0)                       # [n] total attention received by each token
    attn_tok = int(recv.argmax().item())
    attn_ratio = float(recv.max().item() / (recv.mean().item() + 1e-9))
    return dict(n=n, mass_tok=mass_tok, mass_dims=mass_dims, mass_ratio=mass_ratio,
                attn_tok=attn_tok, attn_ratio=attn_ratio,
                attn_recv_tok0=float(recv[0].item()), attn_recv_masstok=float(recv[mass_tok].item()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    prompts = load_prompts(["prose"]).get("prose", [])[:a.n]
    models = [MODELS[0]] if a.smoke else MODELS
    res = []
    for cfg in models:
        print(f"[bridge] {cfg['tag']} ...", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(cfg["name"])
            model = AutoModelForCausalLM.from_pretrained(
                cfg["name"], torch_dtype=torch.bfloat16, attn_implementation="eager").to(a.device).eval()
            rows = [analyze_prompt(model, tok, p, a.device) for p in prompts]
            mass = [r["mass_tok"] for r in rows]; attn = [r["attn_tok"] for r in rows]
            coincide = np.mean([m == n for m, n in zip(mass, attn)])
            o = dict(tag=cfg["tag"], n_prompts=len(rows),
                     mass_tok0_frac=float(np.mean([m == 0 for m in mass])),
                     attn_tok0_frac=float(np.mean([n == 0 for n in attn])),
                     mass_eq_attn_frac=float(coincide),
                     mass_ratio_med=float(np.median([r["mass_ratio"] for r in rows])),
                     attn_ratio_med=float(np.median([r["attn_ratio"] for r in rows])))
            res.append(o)
            print(f"   mass@0 {o['mass_tok0_frac']:.2f} | attn@0 {o['attn_tok0_frac']:.2f} | "
                  f"coincide {o['mass_eq_attn_frac']:.2f} | mass_ratio {o['mass_ratio_med']:.0f}x | attn_ratio {o['attn_ratio_med']:.1f}x")
            del model; torch.cuda.empty_cache() if a.device.startswith("cuda") else None
        except Exception as e:
            print(f"   FAILED {cfg['tag']}: {e}", flush=True); res.append(dict(tag=cfg["tag"], error=str(e)))
    outp = os.path.join(os.path.dirname(__file__), "..", "..", "results",
                        "sink_bridge_smoke_v001.json" if a.smoke else "sink_bridge_v001.json")
    json.dump(res, open(outp, "w"), indent=2)
    print("wrote", outp)


if __name__ == "__main__":
    main()
