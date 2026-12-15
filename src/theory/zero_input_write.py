"""Verification: constant write channel at position 0. Zero the ENTIRE sink-token input to the
formation block; measure the write into the outlier dims vs baseline. LN(0)=beta -> nonzero
input-independent write possible; bias-free RMSNorm block(0)=0 exactly (provable from config:
attention_bias=False, mlp_bias=False, RMSNorm has no beta). GPT-2 result: 77% of the formation write
survives zero input. Source for results/stage7_mechanism_census_v002.json (zero_input_write)."""
import numpy as np, torch, warnings
warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer

name, dims, jump = "gpt2-medium", [268, 238, 580, 265], 4
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32,
                                             attn_implementation="eager").eval()
ids = tok("The quick brown fox jumps over the lazy dog while the sun sets slowly.",
          return_tensors="pt").input_ids
with torch.inference_mode():
    hs = [h[0].numpy() for h in model(ids, output_hidden_states=True).hidden_states]
base_write = np.sqrt(np.mean((hs[jump][0, dims] - hs[jump-1][0, dims])**2))
def zero_hook(m, i, o):
    t = (o[0] if isinstance(o, tuple) else o).clone(); t[0, 0, :] = 0.0
    return (t,) + o[1:] if isinstance(o, tuple) else t
h = model.transformer.h[jump-2].register_forward_hook(zero_hook)
with torch.inference_mode():
    hz = [x[0].numpy() for x in model(ids, output_hidden_states=True).hidden_states]
h.remove()
zero_write = np.sqrt(np.mean(hz[jump][0, dims]**2))
print(f"baseline write {base_write:.1f}; zero-input write {zero_write:.1f} ({100*zero_write/base_write:.0f}%)")
