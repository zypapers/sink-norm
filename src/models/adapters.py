"""
Model adapters — forward-hook capture of the POST-BLOCK residual stream,
following the measurement conventions:

  - FORWARD HOOKS ONLY (output_hidden_states BANNED; version-fragile in transformers 5.x).
  - Capture per-block output residual + the L=0 embedding anchor; fp32-cast at capture.
  - NEVER read the final norm (ln_f / model.norm / final_layer_norm).
  - eval mode, inference_mode, eager attention, deterministic.

Per-family module paths are listed in FAMILY_PATHS.
"""
from __future__ import annotations
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# block-container path, L=0 embedding-anchor path, final-norm path (NOT read)
FAMILY_PATHS = {
    "gpt2":     dict(blocks="transformer.h",      l0="transformer.drop",  final_norm="transformer.ln_f"),
    "gpt_neox": dict(blocks="gpt_neox.layers",    l0="gpt_neox.emb_dropout", final_norm="gpt_neox.final_layer_norm"),
    "llama":    dict(blocks="model.layers",       l0="model.embed_tokens", final_norm="model.norm"),
    "qwen3":    dict(blocks="model.layers",       l0="model.embed_tokens", final_norm="model.norm"),
    # --- extended family set ---
    "gpt_neo":  dict(blocks="transformer.h",      l0="transformer.drop",   final_norm="transformer.ln_f"),
    "gptj":     dict(blocks="transformer.h",      l0="transformer.drop",   final_norm="transformer.ln_f"),
    "opt":      dict(blocks="model.decoder.layers", l0="model.decoder.embed_tokens", final_norm="model.decoder.final_layer_norm"),
    "bloom":    dict(blocks="transformer.h",      l0="transformer.word_embeddings_layernorm", final_norm="transformer.ln_f"),
    "mistral":  dict(blocks="model.layers",       l0="model.embed_tokens", final_norm="model.norm"),
    "gemma2":   dict(blocks="model.layers",       l0="model.embed_tokens", final_norm="model.norm"),
    "olmo2":    dict(blocks="model.layers",       l0="model.embed_tokens", final_norm="model.norm"),
    "olmo":     dict(blocks="model.layers",       l0="model.embed_tokens", final_norm="model.norm"),   # OLMo-1
    "falcon":   dict(blocks="transformer.h",      l0="transformer.word_embeddings", final_norm="transformer.ln_f"),
    "phi":      dict(blocks="model.layers",       l0="model.embed_tokens", final_norm="model.final_layernorm"),
}


def _get(model, path):
    m = model
    for p in path.split("."):
        m = m[int(p)] if p.isdigit() else getattr(m, p)
    return m


class ResidualStreamAdapter:
    """Load a HF causal LM and capture post-block residual streams via forward hooks."""

    def __init__(self, model_name, family="gpt2", device="cpu", dtype=torch.float32):
        self.name = model_name
        self.paths = FAMILY_PATHS[family]
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, attn_implementation="eager")
        self.model.eval().to(device)
        cfg = self.model.config
        # max context window — prompts (512–2048 tok) can exceed a model's positions (GPT-2 = 1024)
        self.max_ctx = getattr(cfg, "n_positions", None) or getattr(cfg, "max_position_embeddings", None) or 1024
        self.n_layers = len(_get(self.model, self.paths["blocks"]))
        self._cache: dict[int, torch.Tensor] = {}
        self._handles = []
        self._register()

    def _register(self):
        def mk(key):
            def hook(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out    # block returns (hidden, ...)
                self._cache[key] = t.detach().to(torch.float32).cpu()
            return hook
        self._handles.append(_get(self.model, self.paths["l0"]).register_forward_hook(mk(0)))
        for i, blk in enumerate(_get(self.model, self.paths["blocks"])):
            self._handles.append(blk.register_forward_hook(mk(i + 1)))

    @torch.inference_mode()
    def residuals(self, text, add_special_tokens=False):
        """Return ({L: [seq, d] fp32 ndarray for L=0..n_layers}, token_ids list).
        L=0 is the embedding anchor; for L>=1, L is the output of block L-1. No chat template."""
        self._cache = {}
        ids = self.tok(text, return_tensors="pt", add_special_tokens=add_special_tokens,
                       truncation=True, max_length=self.max_ctx).input_ids.to(self.device)
        self.model(ids)
        # store fp32 (forward is bf16/fp32 anyway; observables cast to fp64 internally) — halves
        # host RAM vs fp64, which matters for wide (d=4096) 8B models at 2k-token prompts.
        res = {L: v[0].numpy().astype(np.float32) for L, v in sorted(self._cache.items())}
        return res, ids[0].tolist()

    def close(self):
        """Remove hooks AND free the model from GPU (removing only the hooks keeps ~32 GB per
        8B model allocated, OOM-ing subsequent loads)."""
        for h in self._handles:
            h.remove()
        self._handles = []
        self.model = None
        self._cache = {}
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
