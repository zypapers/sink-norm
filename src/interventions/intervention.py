"""BOS massive-activation scaling intervention.

Scales the sink token's massive-activation dimensions by a dose factor, at the origin layer
and onward (keeping the sink suppressed downstream), and measures BOTH the geometry (via
residual capture) and the PERPLEXITY GUARDRAIL at each dose. Dose sweep {1,0.75,0.5,0.25,0.1,0}.

The central confound: suppressing the sink DEGRADES the model. A faster-collapsing geometry
in a BROKEN model proves nothing. The pinning claim requires a GRADED geometric response at doses
where perplexity is still within the guardrail band (≤10% ppl increase vs dose=1.0).
"""
from __future__ import annotations
import sys, os
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "models"))
from adapters import FAMILY_PATHS, _get
from transformers import AutoModelForCausalLM, AutoTokenizer

DOSES = (1.0, 0.75, 0.5, 0.25, 0.1, 0.0)
GUARDRAIL_PPL_FRAC = 0.10          # ≤10% perplexity increase vs dose=1.0 = "released"; above = "broken"


class InterventionAdapter:
    """Scales sink_token's sink_dims by `dose` at every block from origin_layer onward, and
    captures post-block residuals. set_dose(d); residuals(text); perplexity(text)."""

    def __init__(self, model_name, family, sink_dims, origin_layer, sink_token=0,
                 all_layers_from_origin=True, n_window=None, device="cpu", dtype=torch.float32):
        self.paths = FAMILY_PATHS[family]
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, attn_implementation="eager").eval().to(device)
        cfg = self.model.config
        self.max_ctx = getattr(cfg, "n_positions", None) or getattr(cfg, "max_position_embeddings", None) or 1024
        self.device = device
        self.sink_dims = list(sink_dims)
        self.origin = origin_layer
        self.sink_token = sink_token
        self.all_from_origin = all_layers_from_origin
        self.n_window = n_window          # if set: scale only `n_window` layers from origin (overrides all_from_origin)
        self.dose = 1.0
        self._cache = {}
        self._iv_handles = []       # intervention hooks (re-registerable via set_scale_blocks)
        self._cap_handles = []      # capture hooks (persistent)
        self.scale_blocks = []
        self._register()

    def _scale(self, out):
        t = out[0] if isinstance(out, tuple) else out
        if self.dose != 1.0 and t.shape[1] > self.sink_token:
            t = t.clone()
            t[:, self.sink_token, self.sink_dims] = t[:, self.sink_token, self.sink_dims] * self.dose
            return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
        return None                                       # None -> leave output unchanged

    def _default_blocks(self):
        """block indices to scale, from origin / n_window / all_from_origin (block i output == layer i+1)."""
        blocks = _get(self.model, self.paths["blocks"])
        lo = self.origin - 1
        if self.n_window is not None:
            return list(range(lo, min(lo + self.n_window, len(blocks))))   # window of n_window layers from origin
        if self.all_from_origin:
            return list(range(lo, len(blocks)))
        return [lo]

    def _register(self):
        blocks = _get(self.model, self.paths["blocks"])
        # capture hooks (persistent): run AFTER any intervention hook on the same block -> see scaled residual
        def mk(key):
            def hook(_m, _i, out):
                t = out[0] if isinstance(out, tuple) else out
                self._cache[key] = t.detach().to(torch.float32).cpu()
            return hook
        self._cap_handles.append(_get(self.model, self.paths["l0"]).register_forward_hook(mk(0)))
        for i, blk in enumerate(blocks):
            self._cap_handles.append(blk.register_forward_hook(mk(i + 1)))
        # intervention hooks use prepend=True so they ALWAYS fire before the (earlier-registered) capture
        # hook on the same block -> capture sees the SCALED residual, regardless of re-registration order.
        self.set_scale_blocks(self._default_blocks())

    def set_scale_blocks(self, block_idxs):
        """Set which block-output residuals get the sink scaled (token `sink_token`, `sink_dims`).
        Re-registers only the intervention hooks; capture hooks are untouched. block i output == layer i+1."""
        for h in self._iv_handles:
            h.remove()
        self._iv_handles = []
        blocks = _get(self.model, self.paths["blocks"])
        self.scale_blocks = list(block_idxs)
        for i in self.scale_blocks:
            self._iv_handles.append(
                blocks[i].register_forward_hook(lambda m, inp, out: self._scale(out), prepend=True))

    def set_window(self, n_window):
        """Convenience: scale a window of `n_window` layers starting at origin (layer origin .. origin+n_window-1)."""
        lo = self.origin - 1
        blocks = _get(self.model, self.paths["blocks"])
        self.set_scale_blocks(range(lo, min(lo + n_window, len(blocks))))

    def set_ablate_once_at(self, layer):
        """Convenience: scale ONLY at `layer` (block layer-1 output)."""
        self.set_scale_blocks([layer - 1])

    def set_dose(self, d):
        self.dose = float(d)

    def _ids(self, text):
        return self.tok(text, return_tensors="pt", add_special_tokens=False,
                        truncation=True, max_length=self.max_ctx).input_ids.to(self.device)

    @torch.inference_mode()
    def residuals(self, text):
        self._cache = {}
        ids = self._ids(text)
        self.model(ids)
        return {L: v[0].numpy().astype(np.float32) for L, v in sorted(self._cache.items())}, ids[0].tolist()

    @torch.inference_mode()
    def perplexity(self, text):
        ids = self._ids(text)
        out = self.model(ids, labels=ids)
        return float(torch.exp(out.loss).item())

    @torch.inference_mode()
    def forward_all(self, text):
        """One forward with labels: returns ({L: fp32 residual}, perplexity, token_ids). Halves passes."""
        self._cache = {}
        ids = self._ids(text)
        out = self.model(ids, labels=ids)
        res = {L: v[0].numpy().astype(np.float32) for L, v in sorted(self._cache.items())}
        return res, float(torch.exp(out.loss).item()), ids[0].tolist()

    def close(self):
        for h in self._iv_handles + self._cap_handles:
            h.remove()
        self._iv_handles = []
        self._cap_handles = []
        self.model = None
        self._cache = {}
        import gc; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
