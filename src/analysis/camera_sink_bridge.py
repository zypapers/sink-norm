"""The paper's sink-bridge check (src/interventions/sink_bridge.analyze_prompt, unchanged) on every model, with the SAME
BOS policy as the restoration census (rebuttal_partial_ablation.py): no special tokens inserted, except Mistral-7B and
Gemma-2-2B, which are run with their BOS token. (The original sink_bridge_v001.json used each tokenizer's default
special tokens, which inserts BOS for Llama; this version aligns the check with the census.)

Per prompt: massive-activation token (argmax over tokens of max |h| at the layer with the largest |activation|),
attention-sink token (argmax of attention received, mean over heads, mid-depth layer), their coincidence, and how often
each is position 0. 24 prose prompts, <=256 tokens, bf16, eager attention.

Usage: python3 src/analysis/camera_sink_bridge.py --tag gpt2medium     (one model per invocation)
Writes results/camera_sink_bridge_<tag>_v001.json (never overwrites).
"""
import argparse, json, os, sys, time
import numpy as np, torch
import warnings; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("../interventions", "../data"):
    sys.path.insert(0, os.path.join(HERE, sub))
from transformers import AutoModelForCausalLM, AutoTokenizer
from sink_bridge import analyze_prompt
from build_prompts import load_prompts

MODELS = {  # tag: (hf name, norm, bos) -- names and BOS policy as in rebuttal_partial_ablation.py
    "gpt2medium": ("gpt2-medium", "LN", False), "pythia14b": ("EleutherAI/pythia-1.4b", "LN", False),
    "gptneo13B": ("EleutherAI/gpt-neo-1.3B", "LN", False), "opt13B": ("facebook/opt-1.3b", "LN", False),
    "bloom17B": ("bigscience/bloom-1b7", "LN", False), "falcon7B": ("tiiuae/falcon-7b", "LN", False),
    "phi2": ("microsoft/phi-2", "LN", False), "gptj6B": ("EleutherAI/gpt-j-6b", "LN", False),
    "olmo1B": ("allenai/OLMo-1B-hf", "LN-nonparam", False), "olmo7B": ("allenai/OLMo-7B-hf", "LN-nonparam", False),
    "Llama321B": ("meta-llama/Llama-3.2-1B", "RMS", False), "Llama318B": ("meta-llama/Llama-3.1-8B", "RMS", False),
    "Qwen38B": ("Qwen/Qwen3-8B", "RMS", False), "mistral7B": ("mistralai/Mistral-7B-v0.1", "RMS", True),
    "gemma2_2B": ("google/gemma-2-2b", "RMS", True), "olmo2_7B": ("allenai/OLMo-2-1124-7B", "RMS-postnorm", False),
}

ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()
out_path = os.path.join(HERE, "..", "..", "results", f"camera_sink_bridge_{a.tag}_v001.json")
assert not os.path.exists(out_path), f"refusing to overwrite {out_path}"
name, norm, bos = MODELS[a.tag]
t0 = time.time()
prompts = load_prompts(["prose"])["prose"][:24]
tok0 = AutoTokenizer.from_pretrained(name)
tok = lambda text, **kw: tok0(text, add_special_tokens=bos, **kw)      # census BOS policy; analyze_prompt unchanged
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="eager").to(a.device).eval()
rows = [analyze_prompt(model, tok, p, a.device) for p in prompts]
first_ids = [int(tok(p, return_tensors="pt", truncation=True, max_length=256).input_ids[0, 0]) for p in prompts]
o = dict(_meta=dict(desc="sink bridge, census BOS policy", model=name, norm=norm, bos=bos,
                    bos_token_id=tok0.bos_token_id, script="src/analysis/camera_sink_bridge.py",
                    runtime_s=round(time.time() - t0, 1)),
         tag=a.tag, n_prompts=len(rows),
         mass_tok0_frac=float(np.mean([r["mass_tok"] == 0 for r in rows])),
         attn_tok0_frac=float(np.mean([r["attn_tok"] == 0 for r in rows])),
         mass_eq_attn_frac=float(np.mean([r["mass_tok"] == r["attn_tok"] for r in rows])),
         mass_ratio_med=float(np.median([r["mass_ratio"] for r in rows])),
         attn_ratio_med=float(np.median([r["attn_ratio"] for r in rows])),
         first_token_is_bos_frac=float(np.mean([i == tok0.bos_token_id for i in first_ids])),
         n_distinct_first_tokens=len(set(first_ids)), rows=rows)
json.dump(o, open(out_path, "w"), indent=1)
print({k: v for k, v in o.items() if k not in ("rows", "_meta")}, f"{time.time() - t0:.0f}s")
