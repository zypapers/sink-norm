"""β_eff / λ_eff estimators + smallness-condition (1.22) evaluation.

Translates the toy parameters to measurable per-model, per-context proxies:
  beta_eff(layer) = mean_content||q|| * mean_content||k|| * scaling   (coefficient on cos in the attn
                    logit; toy weight ∝ e^{beta cos}) — the interaction strength per layer.
  a_n(beta) = n^2 I_n(beta) (modified Bessel); sup_n a_n via scipy.
  LHS = sum over content-processing layers (>=origin) of sup_n a_n(beta_layer)   (discrete ∫_0^t)
  lambda_eff(N) = decay rate of post-softmax attention vs token distance on IID prompts
                  (fit log mean_attn(d) ~ -lambda_eff * d/N).  [proxy; RoPE gap flagged]
  RHS = min(3 - sqrt(3), 2(1 - e^{-lambda_eff})).
Uses the VERIFIED explicit-causal attention (== eager on all 5 models) with measurement capture.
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
from scipy.special import ive   # exponentially-scaled I_n: ive(n,b)=I_n(b)e^{-b}; avoids overflow

C_UNIV = 3 - math.sqrt(3)       # ~1.2679, the universal bound in (1.22)

# measurement state (one adapter active at a time)
_M = {"active": False, "min_layer": 0, "beta": {}, "dist_num": {}, "dist_den": {}, "maxdist": 0}


def _repeat_kv(h, n):
    b, k, s, d = h.shape
    return h if n == 1 else h[:, :, None, :, :].expand(b, k, n, s, d).reshape(b, k * n, s, d)


def _measure_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    ks = _repeat_kv(key, getattr(module, "num_key_value_groups", 1))
    vs = _repeat_kv(value, getattr(module, "num_key_value_groups", 1))
    aw = torch.matmul(query, ks.transpose(2, 3)) * scaling
    ql, kl = query.shape[-2], ks.shape[-2]
    aw = aw + torch.full((ql, kl), float("-inf"), device=aw.device, dtype=aw.dtype).triu(1 + (kl - ql))
    aw = nn.functional.softmax(aw, dim=-1, dtype=torch.float32).to(query.dtype)
    if _M["active"]:
        li = getattr(module, "layer_idx", None)
        if li is not None and li >= _M["min_layer"]:
            qn = query.float().norm(dim=-1).mean().item()      # mean ||q|| over heads,positions
            kn = ks.float().norm(dim=-1).mean().item()
            _M["beta"].setdefault(li, []).append(qn * kn * scaling)
            # attention vs distance: sum aw over (query j, key k) into distance bin d=j-k
            a = aw[0].float().mean(0)                            # [q,k] mean over heads
            q_idx = torch.arange(ql, device=a.device)[:, None]
            k_idx = torch.arange(kl, device=a.device)[None, :]
            dist = (q_idx - k_idx)                               # >=0 lower triangle
            mask = dist >= 0
            d = dist[mask].cpu().numpy().astype(np.int64); w = a[mask].cpu().numpy().astype(np.float64)
            num_arr = np.bincount(d, weights=w); den_arr = np.bincount(d)
            num = _M["dist_num"]; den = _M["dist_den"]
            for dd in range(len(num_arr)):
                if den_arr[dd]:
                    num[dd] = num.get(dd, 0.0) + float(num_arr[dd]); den[dd] = den.get(dd, 0.0) + float(den_arr[dd])
    out = torch.matmul(aw, vs).transpose(1, 2).contiguous()
    return out, aw


ALL_ATTENTION_FUNCTIONS["measure"] = _measure_forward


def sup_a_n(beta, nmax=None):
    """sup_{n>=1} n^2 I_n(beta). Uses ive (scaled) so a_n/e^beta = n^2 ive(n,beta); argmax is
    scale-invariant, then multiply back e^beta. Returns (sup_value, argmax_n)."""
    if beta <= 0:
        return 0.0, 1
    nmax = nmax or int(max(20, 4 * beta + 20))
    ns = np.arange(1, nmax + 1)
    scaled = ns ** 2 * ive(ns, beta)          # = a_n * e^{-beta}
    k = int(np.argmax(scaled))
    return float(scaled[k] * math.exp(beta)), int(ns[k])


class Estimator:
    def __init__(self, model_name, family, origin, device="cpu", dtype=torch.float32, max_ctx=None):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, attn_implementation="measure").eval().to(device)
        cfg = self.model.config
        mc = getattr(cfg, "n_positions", None) or getattr(cfg, "max_position_embeddings", None) or 1024
        self.max_ctx = min(mc, max_ctx) if max_ctx else mc
        self.device = device; self.origin = origin
        self.n_layers = len(_get(self.model, FAMILY_PATHS[family]["blocks"]))

    @torch.inference_mode()
    def measure(self, prompts):
        """Run prompts; return per-layer beta_eff and the attention-vs-distance profile."""
        _M.update(active=True, min_layer=self.origin - 1, beta={}, dist_num={}, dist_den={}, maxdist=0)
        for p in prompts:
            ids = self.tok(p, return_tensors="pt", add_special_tokens=False,
                           truncation=True, max_length=self.max_ctx).input_ids.to(self.device)
            self.model(ids)
        _M["active"] = False
        beta_by_layer = {L: float(np.mean(v)) for L, v in _M["beta"].items()}
        dists = sorted(_M["dist_num"])
        attn_by_dist = {d: _M["dist_num"][d] / _M["dist_den"][d] for d in dists if _M["dist_den"][d] > 0}
        return beta_by_layer, attn_by_dist

    def close(self):
        self.model = None
        import gc; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def lambda_eff_from_decay(attn_by_dist, N, dmin=1):
    """Fit log(mean_attn(d)) ~ intercept - lambda_eff * (d/N) over d in [dmin, N]. Return lambda_eff."""
    ds = np.array([d for d in attn_by_dist if d >= dmin and attn_by_dist[d] > 0], float)
    if len(ds) < 5:
        return float("nan")
    ys = np.log(np.array([attn_by_dist[int(d)] for d in ds]))
    x = ds / N
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
    return float(-coef[1])            # lambda_eff = -slope


def evaluate_condition(beta_by_layer, lambda_eff, origin, n_layers):
    """LHS = sum_{layer>=origin} sup_n a_n(beta_layer);  RHS = min(3-sqrt3, 2(1-e^-lambda))."""
    lhs = 0.0; sups = {}
    for L, b in beta_by_layer.items():
        s, argn = sup_a_n(b)
        sups[L] = (b, s, argn); lhs += s
    rhs = min(C_UNIV, 2 * (1 - math.exp(-lambda_eff))) if np.isfinite(lambda_eff) else float("nan")
    return dict(LHS=lhs, RHS=rhs, R=lhs / rhs if (np.isfinite(rhs) and rhs > 0) else float("nan"),
                lambda_eff=lambda_eff, per_layer=sups)
