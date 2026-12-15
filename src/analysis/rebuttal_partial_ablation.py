"""Does the block after a formed sink compensate for
a partial or full removal of the sink's outlier mass, in magnitude, direction, and attention received?

Setup identical to the census (results/stage7_mechanism_census_v002.json): position-0 sink, the model's
saved outlier dims O, 24 prose prompts, 256 tokens, bf16. Mistral and Gemma-2 use BOS; the other models do not. At hidden
state l in {j, j+1} (j = jump layer, abrupt_jump_profile_v001) the sink's O-coordinates are either
scaled by a dose in {0.75, 0.5, 0.25, 0.1, 0} or replaced by the content-token mean on O, once; all
later blocks run unmodified. Per prompt, with h = baseline, h~ = intervened, Delta = h_l,O - h~_l,O:
  rho      = rms(h~_{l+1,O}) / rms(h_{l+1,O})            (dose 0 == census R1(l))
  kappa    = <w~ - w, Delta> / |Delta|^2,  w = h_{l+1,O} - h_{l,O},  w~ = h~_{l+1,O} - h~_{l,O}
             (share of the removed vector the block writes back; 1 = full compensation, 0 = none)
  cos_O    = cos(h~_{l+1,O}, h_{l+1,O});  cos_full = same over all coordinates of position 0
  attn_next= attention mass content queries put on position 0 in the block reading h_{l+1}, ratio to base
  attn_down= same, pooled over every block from l+1 to the last
  ppl_frac = perplexity increase vs. baseline
"""
import argparse, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("../interventions", "../models", "../data", "../analysis"):
    sys.path.insert(0, os.path.join(HERE, sub))
from intervention import InterventionAdapter
from build_prompts import load_prompts

R = os.path.join(HERE, "..", "..", "results")
MAX_TOKENS, N_PROMPTS = 256, 24
DOSES = (0.75, 0.5, 0.25, 0.1, 0.0)
CORE_DIMS = {"gpt2medium": [268, 238, 580, 265], "pythia14b": [1317, 1211, 1514, 608],
             "Llama321B": [400, 698, 2029, 1159], "Llama318B": [788, 1384, 4062, 290],
             "Qwen38B": [2276, 233, 1838, 4081]}          # = run_stage4_pathB.MODELS (census source)
MODELS = {  # tag: (hf name, family, norm, bos)
    "gpt2medium": ("gpt2-medium", "gpt2", "LN", False), "pythia14b": ("EleutherAI/pythia-1.4b", "gpt_neox", "LN", False),
    "gptneo13B": ("EleutherAI/gpt-neo-1.3B", "gpt_neo", "LN", False), "opt13B": ("facebook/opt-1.3b", "opt", "LN", False),
    "bloom17B": ("bigscience/bloom-1b7", "bloom", "LN", False), "falcon7B": ("tiiuae/falcon-7b", "falcon", "LN", False),
    "phi2": ("microsoft/phi-2", "phi", "LN", False), "gptj6B": ("EleutherAI/gpt-j-6b", "gptj", "LN", False),
    "Llama321B": ("meta-llama/Llama-3.2-1B", "llama", "RMS", False), "Llama318B": ("meta-llama/Llama-3.1-8B", "llama", "RMS", False),
    "Qwen38B": ("Qwen/Qwen3-8B", "qwen3", "RMS", False), "mistral7B": ("mistralai/Mistral-7B-v0.1", "mistral", "RMS", True),
    "gemma2_2B": ("google/gemma-2-2b", "gemma2", "RMS", True),     # with BOS: rebuttal_bos_gemma2_2B_v001.json
    "olmo1B": ("allenai/OLMo-1B-hf", "olmo", "LN-nonparam", False), "olmo7B": ("allenai/OLMo-7B-hf", "olmo", "LN-nonparam", False),
}


def model_cfg(tag):
    """outlier dims and jump layer exactly as the census used them."""
    if tag in CORE_DIMS:
        dims = CORE_DIMS[tag]
    elif tag == "mistral7B":
        dims = json.load(open(os.path.join(R, "mistral_bos_remeasure_v001.json")))["outlier_dims"]
    elif tag == "gemma2_2B":
        d = json.load(open(os.path.join(R, "rebuttal_bos_gemma2_2B_v001.json")))
        return d["outlier_dims"], d["jump_j"]
    elif tag.startswith("olmo"):
        d = json.load(open(os.path.join(R, f"rebuttal_olmo_regen_{tag}_v001.json")))
        return d["outlier_dims"], d["jump_j"]
    else:
        dims = json.load(open(os.path.join(R, f"stage6_regen_{tag}_v001.json")))["outlier_dims"]
    j = json.load(open(os.path.join(R, "abrupt_jump_profile_v001.json")))["models"][tag]["jump_layer"]
    return dims, j


class Probe(InterventionAdapter):
    mode = "scale"

    def _scale(self, out):                     # called by the ablate-once hook on hidden state l
        t = out[0] if isinstance(out, tuple) else out
        if self.mode == "scale" and self.dose == 1.0:
            return None
        t = t.clone()
        if self.mode == "mean":
            t[:, 0, self.sink_dims] = t[:, 1:, :][:, :, self.sink_dims].mean(1)
        else:
            t[:, 0, self.sink_dims] = t[:, 0, self.sink_dims] * self.dose
        return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t

    def _ids(self, text):
        return self.tok(text, return_tensors="pt", add_special_tokens=self.bos,
                        truncation=True, max_length=self.max_ctx).input_ids.to(self.device)

    @torch.inference_mode()
    def run(self, text):
        self._cache = {}
        ids = self._ids(text)
        out = self.model(ids, labels=ids, output_attentions=True)
        att = [None if a is None else float(a[0, :, 1:, 0].float().mean()) for a in out.attentions]
        res = {L: v[0].numpy().astype(np.float64) for L, v in self._cache.items()}
        return res, att, float(torch.exp(out.loss))


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def rms(a):
    return float(np.sqrt(np.mean(a ** 2)))


def boot(x, n=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) == 0:
        return dict(mean=None, ci95=None, n=0)
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (n, len(x))).mean(1)
    return dict(mean=float(x.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=len(x))


def run_model(tag, device, version):
    name, family, norm, bos = MODELS[tag]
    dims, j = model_cfg(tag)
    out_path = os.path.join(R, f"rebuttal_partial_ablation_{tag}_{version}.json")
    assert not os.path.exists(out_path), f"{out_path} exists; bump version"
    prompts = load_prompts(["prose"])["prose"][:N_PROMPTS]
    ad = Probe(name, family, dims, origin_layer=j, device=device, dtype=torch.bfloat16)
    ad.bos = bos
    ad.max_ctx = min(ad.max_ctx, MAX_TOKENS)
    O = np.array(dims)
    conds = [("dose", d) for d in DOSES] + [("mean", None)]
    per = {(l, c): {k: [] for k in ("alpha_eff", "rho", "kappa", "cos_O", "cos_full", "attn_next", "attn_down", "ppl_frac")}
           for l in (j, j + 1) for c in conds}
    nL = None
    for p in prompts:
        ad.mode, ad.dose = "scale", 1.0
        ad.set_scale_blocks([])
        hb, ab, ppl_b = ad.run(p)
        nL = len(ab)
        for l in (j, j + 1):
            ad.set_ablate_once_at(l)
            for c in conds:
                ad.mode, ad.dose = ("mean", 0.0) if c[0] == "mean" else ("scale", c[1])
                ht, at, ppl_t = ad.run(p)
                hl, hl1, tl, tl1 = hb[l][0, O], hb[l + 1][0, O], ht[l][0, O], ht[l + 1][0, O]
                delta = hl - tl
                m = per[(l, c)]
                m["alpha_eff"].append(rms(tl) / rms(hl))
                m["rho"].append(rms(tl1) / rms(hl1))
                m["kappa"].append(float(((tl1 - tl) - (hl1 - hl)) @ delta / (delta @ delta)))
                m["cos_O"].append(cos(tl1, hl1))
                m["cos_full"].append(cos(ht[l + 1][0], hb[l + 1][0]))
                if ab[l + 1] is not None and at[l + 1] is not None:
                    m["attn_next"].append(at[l + 1] / ab[l + 1])
                    m["attn_down"].append(sum(at[l + 1:]) / sum(ab[l + 1:]))
                m["ppl_frac"].append(ppl_t / ppl_b - 1)
    ad.close()
    summary = {f"l={l}|{'mean' if c[0] == 'mean' else 'dose=' + str(c[1])}": {k: boot(v) for k, v in m.items()}
               for (l, c), m in per.items()}
    out = dict(_meta=dict(desc=__doc__.strip(), model=name, norm=norm, bos=bos, outlier_dims=dims, jump_j=j,
                          n_layers=nL, n_prompts=len(prompts), max_tokens=MAX_TOKENS, dtype="bf16"),
               summary=summary)
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"{tag} ({norm}) j={j}  saved {os.path.basename(out_path)}")
    for k, v in summary.items():
        g = lambda key: v[key]["mean"]
        f = lambda x: "  n/a " if x is None else f"{x:6.3f}"
        print(f"  {k:14s} a_eff={f(g('alpha_eff'))} rho={f(g('rho'))} kappa={f(g('kappa'))} cosO={f(g('cos_O'))} "
              f"cosF={f(g('cos_full'))} attN={f(g('attn_next'))} attD={f(g('attn_down'))} ppl+={f(g('ppl_frac'))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--version", default="v001")
    a = ap.parse_args()
    for t in a.models.split(","):
        run_model(t, a.device, a.version)
