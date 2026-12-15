"""ATTENTION-LEVEL sink intervention.

Down-weights the attention mass content tokens place ON the sink token, instead of zeroing the sink's
residual value. Injects log(dose) into the sink's pre-softmax attention column, so its post-softmax
weight scales by `dose` and the rest renormalize (dose=0 -> sink removed from attention). The sink's
RESIDUAL value is never touched, so normalization is preserved -> isolates the sink's ATTENTION role
from its NORMALIZATION-anchor role (the confound that made residual-zeroing collapse RMSNorm models).

Implemented as a custom attention function registered in ALL_ATTENTION_FUNCTIONS; the model is loaded
with attn_implementation='attnsink'. Per-layer control via module.layer_idx (>= min_layer). Residual
capture (for geometry) is unchanged (post-block forward hooks). One adapter active at a time (module-
level STATE), which is how the runners use it (sequential per model).
"""
from __future__ import annotations
import sys, os, math
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "models"))
from adapters import FAMILY_PATHS, _get
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

# module-level state (the custom attn fn reads this; one active adapter at a time)
_STATE = {"dose": 1.0, "sink_token": 0, "min_layer": 0}


def _repeat_kv(h, n):
    b, k, s, d = h.shape
    if n == 1:
        return h
    return h[:, :, None, :, :].expand(b, k, n, s, d).reshape(b, k * n, s, d)


def _attnsink_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    ks = _repeat_kv(key, getattr(module, "num_key_value_groups", 1))
    vs = _repeat_kv(value, getattr(module, "num_key_value_groups", 1))
    aw = torch.matmul(query, ks.transpose(2, 3)) * scaling
    # Explicit causal mask (batch=1, single sequence, no padding). VERIFIED to reproduce eager exactly
    # on all 5 core models (no sliding-window). We ignore the passed attention_mask because its form
    # varies per model (None / additive / different shape); explicit
    # causal is unambiguous here. If padding/batching is ever added, this must be revisited.
    ql, kl = query.shape[-2], ks.shape[-2]
    aw = aw + torch.full((ql, kl), float("-inf"), device=aw.device, dtype=aw.dtype).triu(1 + (kl - ql))
    li = getattr(module, "layer_idx", None)
    st = _STATE["sink_token"]
    if _STATE["dose"] != 1.0 and li is not None and li >= _STATE["min_layer"] and aw.shape[-1] > st:
        # log(dose) into the sink key column -> post-softmax sink weight *= dose (rest renormalize).
        # query row == sink attends only to itself under causal mask -> single-element softmax => no NaN.
        aw[..., st] = aw[..., st] + math.log(max(_STATE["dose"], 1e-20))
    aw = nn.functional.softmax(aw, dim=-1, dtype=torch.float32).to(query.dtype)
    aw = nn.functional.dropout(aw, p=dropout, training=module.training)
    out = torch.matmul(aw, vs).transpose(1, 2).contiguous()
    return out, aw


ALL_ATTENTION_FUNCTIONS["attnsink"] = _attnsink_forward


class AttentionSinkAdapter:
    """Down-weight attention TO the sink token by `dose` at layers >= origin. Residual value untouched.
    set_dose(d); forward_all(text)->(res,ppl,ids); residuals(text); perplexity(text)."""

    def __init__(self, model_name, family, sink_token=0, origin=0, device="cpu", dtype=torch.float32):
        self.paths = FAMILY_PATHS[family]
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, attn_implementation="attnsink").eval().to(device)
        cfg = self.model.config
        self.max_ctx = getattr(cfg, "n_positions", None) or getattr(cfg, "max_position_embeddings", None) or 1024
        self.device = device
        self.sink_token = sink_token
        self.origin = origin
        self.dose = 1.0
        self._cache = {}
        self._cap = []
        self._register_capture()
        self._apply_state()

    def _register_capture(self):
        blocks = _get(self.model, self.paths["blocks"])
        def mk(key):
            def hook(_m, _i, out):
                t = out[0] if isinstance(out, tuple) else out
                self._cache[key] = t.detach().to(torch.float32).cpu()
            return hook
        self._cap.append(_get(self.model, self.paths["l0"]).register_forward_hook(mk(0)))
        for i, blk in enumerate(blocks):
            self._cap.append(blk.register_forward_hook(mk(i + 1)))

    def _apply_state(self):
        _STATE["dose"] = self.dose
        _STATE["sink_token"] = self.sink_token
        _STATE["min_layer"] = self.origin - 1        # layer_idx is 0-based; origin layer L == layer_idx L-1

    def set_dose(self, d):
        self.dose = float(d); self._apply_state()

    def _ids(self, text):
        return self.tok(text, return_tensors="pt", add_special_tokens=False,
                        truncation=True, max_length=self.max_ctx).input_ids.to(self.device)

    @torch.inference_mode()
    def forward_all(self, text):
        self._cache = {}; self._apply_state()
        ids = self._ids(text)
        out = self.model(ids, labels=ids)
        res = {L: v[0].numpy().astype(np.float32) for L, v in sorted(self._cache.items())}
        return res, float(torch.exp(out.loss).item()), ids[0].tolist()

    @torch.inference_mode()
    def residuals(self, text):
        self._cache = {}; self._apply_state()
        ids = self._ids(text)
        self.model(ids)
        return {L: v[0].numpy().astype(np.float32) for L, v in sorted(self._cache.items())}, ids[0].tolist()

    @torch.inference_mode()
    def perplexity(self, text):
        self._apply_state()
        ids = self._ids(text)
        return float(torch.exp(self.model(ids, labels=ids).loss).item())

    def close(self):
        for h in self._cap:
            h.remove()
        self._cap = []
        self.model = None
        self._cache = {}
        import gc; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
