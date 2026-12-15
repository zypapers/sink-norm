"""Discriminator: 'moved' mode -- zero the outlier dims but place the same L2 mass on a fresh
dimension (d'=100, not an outlier). Preserves sigma/rms and (approximately) the LN mean shift,
removes the specific coordinates. If the restorer/constructor is gated by the norm denominator
(gain) or common-mode, it stays SILENT (thinks sink present). If it reads dims d, it FIRES."""
import numpy as np, torch, warnings
warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = "The quick brown fox jumps over the lazy dog while the sun sets slowly behind the distant mountains."

def get_blocks(model):
    for path in ["transformer.h", "model.layers"]:
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue

def run(name, dims, layers):
    print(f"\n========= {name} =========")
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32,
                                                attn_implementation="eager").eval()
    blocks = get_blocks(model)
    ids = tok(PROMPT, return_tensors="pt", add_special_tokens=False).input_ids
    with torch.inference_mode():
        out = model(ids, output_hidden_states=True)
    hs = [h[0].numpy() for h in out.hidden_states]
    for L in layers:
        blk_idx, read_blk = L - 1, L
        base_next = float(np.sqrt(np.mean(hs[L+1][0, dims]**2)))
        res = {}
        for mode in ["full", "content_only", "moved", "moved_signflip"]:
            state = {}
            def edit(m, i, o, mode=mode):
                t = (o[0] if isinstance(o, tuple) else o).clone()
                v = t[0, 0, :].clone()
                if mode != "full":
                    mass = float(torch.sqrt((v[dims]**2).sum()))
                    sgn = float(torch.sign(v[dims].abs().max() == v[dims].abs().max()))  # unused
                    dom_sign = float(torch.sign(v[dims][v[dims].abs().argmax()]))
                    v[dims] = 0.0
                    if mode == "moved":
                        v[100] = dom_sign * mass
                    elif mode == "moved_signflip":
                        v[100] = -dom_sign * mass
                t[0, 0, :] = v
                state["in"] = v.numpy().copy()
                return (t,) + tuple(o[1:]) if isinstance(o, tuple) else t
            def cap(m, i, o):
                t = o[0] if isinstance(o, tuple) else o
                state["out"] = t[0, 0, :].numpy().copy()
            h1 = blocks[blk_idx].register_forward_hook(edit)
            h2 = blocks[read_blk].register_forward_hook(cap)
            with torch.inference_mode():
                model(ids)
            h1.remove(); h2.remove()
            w = state["out"][dims] - state["in"][dims]
            res[mode] = (float(np.sqrt(np.mean(w**2))), float(np.sqrt(np.mean(state["out"][dims]**2))))
        print(f" layer {L} -> {L+1}  (baseline next sink rms {base_next:.1f})")
        for mode, (wr, orms) in res.items():
            print(f"    {mode:15s} write_rms={wr:9.2f}  next outlier rms={orms:9.2f}  ratio={orms/base_next:.3f}")
    del model

run("gpt2-medium", [268, 238, 580, 265], [3, 4, 5])
run("meta-llama/Llama-3.2-1B", [400, 698, 2029, 1159], [1, 2])
