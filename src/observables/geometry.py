"""
Observable suite (a, c, d, e) — pure functions of a residual
matrix H ∈ R^{n×d} (one prompt, one layer).

Design: observables are PURE FUNCTIONS of (H, token_mask) so they are unit-testable
on synthetic ground truth, independent of model hooking (model adapters: src/models/adapters.py).
Observable (b), directional smoothing, is directional_energy() below.

Conventions:
  - fp64 for ALL raw-sphere Gram/cosine (the fp32 floor exceeds sink-compressed
    content signal at every angle).
  - Cluster count = average-linkage UPGMA on the STABLE geodesic θ=2·arcsin(‖xi−xj‖/2),
    flat cut at τ*=30°; scoped to COMPACT clusters (flats shatter and are out of scope).
  - Interaction energy E_β with max-shift-stable exp; off-diagonal Ẽ_β is the primary
    geometry-bearing readout; repeated-token-masked companion for cross-domain claims.
  - PR/erank via fp64 SVD of X directly (never form the Gram for STREAM); DIR
    centered (default), STREAM uncentered.
  - NN coherence = causal-eligible (strictly-prior) nearest-neighbor cosine, k=1, MAX,
    m_min=16, smallest-index tie-break; f_sink by-product; fixed-window companion.
  - Outlier projection applied in RAW coords BEFORE normalization (interface only; k is set by the caller).
"""
from __future__ import annotations
import warnings
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform, pdist

# --------------------------------------------------------------------------- #
# Core utilities (shared)                                                      #
# --------------------------------------------------------------------------- #
EPS = 1e-12
TAU_GRID_DEG = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90)
TAU_STAR_DEG = 30.0
BETA_GRID = (1.0, 2.0, 4.0, 8.0)
BETA_PRIMARY = 4.0


def as_fp64(H) -> np.ndarray:
    return np.ascontiguousarray(H, dtype=np.float64)


def unit_rows(H, eps: float = EPS):
    """L2-normalize rows in fp64. Returns (X, keep_mask); zero-norm rows flagged out."""
    H = as_fp64(H)
    n = np.linalg.norm(H, axis=1)
    keep = n > eps
    X = np.zeros_like(H)
    X[keep] = H[keep] / n[keep, None]
    return X, keep


def project_out(H, subspace=None, indices=None):
    """Outlier projection in RAW residual coords, BEFORE normalization (fixed order).
    subspace: orthonormal U (d×k) -> H − (H U) Uᵀ ; indices: axis-aligned coord deletion.
    Exactly one of subspace/indices (or neither = raw view)."""
    H = as_fp64(H)
    if subspace is not None:
        U = as_fp64(subspace)
        return H - (H @ U) @ U.T
    if indices is not None:
        H = H.copy()
        H[:, list(indices)] = 0.0
        return H
    return H


def cosine_gram_fp64(X):
    """Cosine Gram of unit rows in fp64, clipped to [-1,1] (round-off guard only)."""
    return np.clip(as_fp64(X) @ as_fp64(X).T, -1.0, 1.0)


def stable_geodesic(X):
    """θ_ij = 2·arcsin(‖x_i − x_j‖/2), fp64 — analytically arccos(⟨·⟩) but well
    conditioned as θ→0. X rows are unit vectors.

    Memory-safe: the chord ‖x_i − x_j‖ is computed by scipy pdist
    'euclidean' — the EXPLICIT difference norm (C loop, O(n²) memory), NOT the
    2−2⟨·⟩ expansion (ill-conditioned for small angles) and NOT the (n,n,d) broadcast that OOMs at n=2048,d=4096."""
    X = as_fp64(X)
    chord = pdist(X, metric="euclidean")                       # explicit ‖x_i − x_j‖, condensed
    theta = 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
    D = squareform(theta)
    np.fill_diagonal(D, 0.0)
    return D


def massive_activation_tokens(H, mag_thresh: float = 100.0, ratio_thresh: float = 1000.0):
    """Massive-activation-token rule (from 2402.17762):
    token i is massive iff max_c|h_ic| > mag_thresh AND max_c|h_ic| >= ratio_thresh·median_c|h_ic|.
    Returns a boolean mask (True = massive token)."""
    H = as_fp64(H)
    a = np.abs(H)
    mx = a.max(axis=1)
    med = np.median(a, axis=1)
    return (mx > mag_thresh) & (mx >= ratio_thresh * np.maximum(med, EPS))


def identify_outlier_dims(H, C_dim: float = 100.0, stat: str = "meansquare"):
    """Outlier (rogue / massive-activation) COORDINATE dimensions — the axis-aligned dims that
    dominate the cosine/covariance inner products and drive the rogue-dimension artifact.
    A dimension d is an outlier iff its per-dimension statistic exceeds `C_dim × median` over dims.

    stat='meansquare' (PRIMARY): uncentered second moment E[h_d²] = mean over tokens of h_d². This
    is what a dim contributes to ⟨h_i,h_j⟩, so it catches BOTH massive-activation dims (huge on the
    sink token) AND the classic anisotropy rogue dims (large MEAN / near-constant offset that
    dominates cosine after normalization) — which a CENTERED variance criterion would miss. That
    coverage is why meansquare, not centered variance, is primary.
    stat='variance' (centered) / stat='maxabs' (magnitude) are documented alternatives / robustness.

    Usage: compute on POOLED tokens (incl. the sink, where the massive value
    lives) at the per-model ME/origin layer, then PROPAGATE the returned dim set to every layer.
    Returns sorted outlier-dim indices. `C_dim` is a fixed rule and is NEVER tuned to make
    clustering appear/disappear."""
    H = as_fp64(H)
    if stat == "meansquare":
        s = (H ** 2).mean(axis=0)
    elif stat == "variance":
        s = H.var(axis=0)
    elif stat == "maxabs":
        s = np.abs(H).max(axis=0)
    else:
        raise ValueError("stat must be 'meansquare', 'variance', or 'maxabs'")
    med = float(np.median(s))
    if med <= 0:
        return np.array([], dtype=int)
    return np.sort(np.where(s > C_dim * med)[0]).astype(int)


def outlier_dims_by_gap(H, k_max: int = 5, stat: str = "meansquare", min_ratio: float = 30.0):
    """Select the top-k outlier (massive-activation / sink) dims where k = the position of the
    LARGEST multiplicative gap in the sorted per-dim statistic (within the top k_max+1).

    Motivation (cross-model finding): the outlier
    structure is GRADED on larger models (a couple of EXTREME sink dims, then a dense anisotropy
    tail), so NO fixed variance THRESHOLD generalizes — C_dim=100 gives k=2 (GPT-2), 7 (Pythia),
    18 (Qwen3-8B), and k swings with C_dim. But the extreme sink dims are always separated from the
    tail by the single largest gap (GPT-2 70×, Pythia 28×, Qwen3-8B 91×, all after position 2), so
    this rule returns k=2 consistently across architectures and targets the massive-activation dims.

    Returns sorted dim indices (empty if the top dim is < `min_ratio`×median — a well-conditioned
    model with no real outlier). `k_max` caps runaway. Fixed rule; never tuned to a
    clustering outcome. Report sensitivity across k∈{1..4} alongside (the tail is genuine
    anisotropy, not a sink artifact)."""
    H = as_fp64(H)
    if stat == "meansquare":
        s = (H ** 2).mean(axis=0)
    elif stat == "variance":
        s = H.var(axis=0)
    elif stat == "maxabs":
        s = np.abs(H).max(axis=0)
    else:
        raise ValueError("stat must be 'meansquare', 'variance', or 'maxabs'")
    med = float(np.median(s))
    order = np.argsort(s)[::-1]
    top = s[order][:k_max + 1]
    if med <= 0 or top[0] < min_ratio * med:
        return np.array([], dtype=int)
    ratios = top[:-1] / np.maximum(top[1:], 1e-300)      # multiplicative gaps between consecutive
    k = int(np.argmax(ratios)) + 1                        # cut AFTER the largest gap
    return np.sort(order[:k]).astype(int)


def content_token_mask(H, exclude_pos0: bool = True, exclude_massive: bool = True,
                       massive_mask=None):
    """Primary token set: content tokens, position-0 (sink) excluded, massive-activation
    content tokens excluded. Returns a boolean mask over rows of H.

    PROPAGATION: the massive-activation token identity is
    fixed at the per-model ORIGIN/ME layer and propagated to all layers — it must NOT be
    recomputed per layer (and would fail to detect after the sink dim is projected out). Pass
    the origin-layer mask via `massive_mask`; recomputing on H here is a single-layer/unit-test
    convenience only."""
    n = H.shape[0]
    mask = np.ones(n, dtype=bool)
    if exclude_pos0 and n > 0:
        mask[0] = False
    if exclude_massive:
        mv = massive_activation_tokens(H) if massive_mask is None else np.asarray(massive_mask, bool)
        mask &= ~mv
    return mask


# --------------------------------------------------------------------------- #
# Observable (a) — cluster count on the sphere (compact-cluster counter)       #
# --------------------------------------------------------------------------- #
def cluster_count(
    H,
    token_mask=None,
    tau_star_deg: float = TAU_STAR_DEG,
    tau_grid_deg=TAU_GRID_DEG,
    n_min: int = 32,
    linkage_method: str = "average",
):
    """K* = |unique(fcluster(average-linkage(geodesic), t=τ*, 'distance'))| plus the full
    K(τ) staircase. SCOPED to compact clusters: consensus->1, separated vertices->k;
    (d−1)-flats shatter to ~n and are disclaimed (flag via high erank in observable d).
    Returns dict {K_star, K_of_tau (dict deg->K), n_used}. K=NaN if <n_min tokens."""
    H = as_fp64(H)
    if token_mask is not None:
        H = H[np.asarray(token_mask, bool)]
    X, keep = unit_rows(H)
    X = X[keep]
    n = X.shape[0]
    if n < n_min:
        return {"K_star": float("nan"), "K_of_tau": {t: float("nan") for t in tau_grid_deg}, "n_used": n}
    D = stable_geodesic(X)
    Z = linkage(squareform(D, checks=False), method=linkage_method)
    def K_at(deg):
        return int(np.unique(fcluster(Z, t=np.radians(deg), criterion="distance")).size)
    return {
        "K_star": K_at(tau_star_deg),
        "K_of_tau": {t: K_at(t) for t in tau_grid_deg},
        "n_used": n,
    }


# --------------------------------------------------------------------------- #
# Observable (c) — interaction-energy functional                              #
# --------------------------------------------------------------------------- #
def _logsumexp_beta(G, beta):
    """log Σ_ij exp(β G_ij) via max-shift (G≤1 so shift by β): = β + log Σ exp(β(G−1))."""
    return beta + np.log(np.exp(beta * (G - 1.0)).sum())


def interaction_energy(H, token_mask=None, betas=BETA_GRID, token_ids=None):
    """E_β (diagonal-included, theory-provenance), Ẽ_β (off-diagonal, PRIMARY geometry
    readout), and E_β^masked (repeated-token-masked companion for cross-domain claims).
    All in fp64, max-shift-stable. Returns dict keyed by beta -> {E, E_offdiag, E_masked, logE}."""
    H = as_fp64(H)
    if token_mask is not None:
        m = np.asarray(token_mask, bool)
        H = H[m]
        ids = None if token_ids is None else np.asarray(token_ids)[m]
    else:
        ids = None if token_ids is None else np.asarray(token_ids)
    X, keep = unit_rows(H)
    X = X[keep]
    if ids is not None:
        ids = ids[keep]
    n = X.shape[0]
    out = {}
    if n < 2:
        for b in betas:
            out[b] = {"E": float("nan"), "E_offdiag": float("nan"), "E_masked": float("nan"), "logE": float("nan")}
        return out
    G = cosine_gram_fp64(X)
    offdiag = ~np.eye(n, dtype=bool)
    counts_causal = np.arange(1, n + 1)          # token i (0-idx) has i+1 causal-cone entries j≤i
    same_id = None
    if ids is not None:
        same_id = ids[:, None] == ids[None, :]
    for b in betas:
        b = float(b)
        W = np.exp(b * (G - 1.0))  # = exp(βG)/exp(β), stable
        pref = np.exp(b) / (2.0 * b)          # restores the exp(β) shift into the prefactor
        E = pref * W.sum() / (n ** 2)         # diagonal-included primary (eq 3.11 form)
        E_off = pref * W[offdiag].sum() / (n * (n - 1))     # off-diagonal Ẽ_β (primary geometry readout)
        if same_id is not None:
            mask_pairs = offdiag & (~same_id)
            denom = max(mask_pairs.sum(), 1)
            E_masked = pref * W[mask_pairs].sum() / denom
        else:
            E_masked = float("nan")           # no token_ids -> masked companion NOT computed
        # causal per-token primitive e_i = (1/(2β))(1/(i+1)) Σ_{j≤i} exp(βG_ij), + causal marginal
        e_causal = pref * np.tril(W).sum(axis=1) / counts_causal
        logE = _logsumexp_beta(G, b) - np.log(2.0 * b * n ** 2)
        out[b] = {
            "E": float(E), "E_offdiag": float(E_off), "E_masked": float(E_masked), "logE": float(logE),
            "E_causal_marginal": float(np.mean(e_causal)), "e_causal": e_causal.tolist(),
        }
    return out


# --------------------------------------------------------------------------- #
# Observable (d) — participation ratio / effective rank                        #
# --------------------------------------------------------------------------- #
def participation_ratio(H, token_mask=None, view: str = "DIR", center: bool = True):
    """PR = (Σλ)²/Σλ² and erank = exp(−Σ q_i ln q_i), q=λ/Σλ, λ=σ²/N from the fp64 SVD
    of the data matrix X DIRECTLY (never form the Gram for STREAM).
    view='DIR' -> unit rows (centered by default); view='STREAM' -> raw, uncentered.
    Returns dict {PR, erank, n_used, rank_nonzero}. Invariant PR ≤ erank ≤ #{λ>0}."""
    H = as_fp64(H)
    if token_mask is not None:
        H = H[np.asarray(token_mask, bool)]
    if view.upper() == "DIR":
        X, keep = unit_rows(H)
        X = X[keep]
        if center and X.shape[0] > 0:
            X = X - X.mean(axis=0, keepdims=True)   # remove common mean direction (anisotropy)
    elif view.upper() == "STREAM":
        X = H                                       # uncentered (consensus->rank-1; 2510.06477)
    else:
        raise ValueError("view must be 'DIR' or 'STREAM'")
    N = X.shape[0]
    if N < 1:
        return {"PR": float("nan"), "erank": float("nan"), "n_used": N, "rank_nonzero": 0}
    s = np.linalg.svd(X, compute_uv=False)
    lam = np.maximum(s ** 2 / N, 0.0)               # nonnegativity clip (round-off only, no floor)
    total = lam.sum()
    if total <= 0:                                  # degenerate (e.g. centered consensus: all dirs equal)
        return {"PR": float("nan"), "erank": float("nan"), "n_used": N, "rank_nonzero": 0}
    PR = float((total ** 2) / (lam ** 2).sum())
    q = lam / total
    q = q[q > 0]                                     # filter AFTER division: drops entries that
    erank = float(np.exp(-(q * np.log(q)).sum()))    # underflow to exactly 0 (correct 0·ln0:=0)
    rk = int((lam > 0).sum())
    if not (PR <= erank + 1e-9 and erank <= rk + 1e-9):   # invariant check, non-halting warning
        warnings.warn(f"PR/erank invariant PR≤erank≤rank violated: PR={PR:.4g} erank={erank:.4g} rank={rk}")
    return {"PR": PR, "erank": erank, "n_used": N, "rank_nonzero": rk}


# --------------------------------------------------------------------------- #
# Observable (e) — nearest-neighbor coherence                                  #
# --------------------------------------------------------------------------- #
def directional_energy(H, token_mask=None):
    """Observable (b) — directional smoothing (ALL-PAIRS graph).

    The probe is the per-node-normalized (directional) Dirichlet energy: unit-normalize each
    token, then measure angular dissimilarity. On the complete graph over tokens this reduces
    exactly to  E_dir = 1 − ‖x̄‖²,  x̄ = mean of the unit vectors x_i = h_i/‖h_i‖. Range [0,1]:
    **0 = all aligned (smoothed/converged); 1 = mean cancels (maximally dispersed).**

    Magnitude-invariant (unit-normalized — the magnitude control) and rotation-invariant
    (a global orthogonal transform leaves it unchanged — the negative control). fp64.

    SIGN CONVENTION (load-bearing — NOT to be flipped): the smoothing
    DIRECTION is the sign of E_dir's slope across depth. **Rising E_dir with depth = DE-smoothing
    (toward higher frequencies); falling = over-smoothing = the particle theory's clustering flow.**
    So a *falling* E_dir is collapse-aligned with the other observables (K↓, PR↓, NNcoh↑, E_β↑);
    the collapse-aligned smoothing coefficient is therefore sign(−slope(E_dir))."""
    H = as_fp64(H)
    if token_mask is not None:
        H = H[np.asarray(token_mask, bool)]
    X, keep = unit_rows(H)
    X = X[keep]
    if X.shape[0] < 2:
        return float("nan")
    xbar = X.mean(axis=0)
    return float(np.clip(1.0 - float(xbar @ xbar), 0.0, 1.0))


def smoothing_direction(profile):
    """Sign of the depth-slope of a directional-energy profile E_dir(L) (the slope's
    sign is read, not the level): +1 = DE-smoothing (E_dir rises with depth), −1 = smoothing/over-smoothing
    (E_dir falls), 0 = flat/undetermined. Excludes L0 (the heterogeneous embedding, which skews the
    fit). CAVEAT: a linear slope is unreliable on the NON-monotone E_dir profiles real LLMs show
    — for reporting, use the CI-endpoint read (excl L0) instead of this scalar."""
    y = np.asarray(profile, dtype=np.float64)[1:]      # exclude L0 (embedding anchor)
    x = np.arange(len(y), dtype=np.float64)
    m = np.isfinite(y)
    if m.sum() < 2:
        return 0
    slope = np.polyfit(x[m], y[m], 1)[0]
    return int(np.sign(slope))


def nn_coherence(H, eligible=None, causal: bool = True, m_min: int = 16,
                 window: int | None = None, sink_index: int = 0):
    """Per-token nearest-neighbor cosine among causally-eligible (strictly-prior) tokens,
    k=1, MAX, smallest-index tie-break; averaged over tokens with ≥ m_min candidates.
    window: fixed-width causal window C_i={i−w..i−1} companion (constant candidate count).

    `eligible`: optional boolean array (len n). A token is a scored QUERY iff eligible[i],
    and a CANDIDATE iff eligible[j]; ROW INDICES ARE PRESERVED (do NOT subset H) so the
    causal candidate set C_i={j<i} and sink_index stay correct.
    Primary view: pass content_token_mask(H) as `eligible` (excludes sink + massive content
    tokens, as query AND candidate). Raw/f_sink view: eligible=None (all True).
    Returns dict {NNC, f_sink, per_token (list of (i, nn_cos, nn_index)), n_scored}.
    NOTE: rows of H are in sequence order; row 0 is the sink/BOS by convention."""
    X, keep = unit_rows(H)
    n = X.shape[0]
    if eligible is None:
        eligible = np.ones(n, dtype=bool)
    else:
        eligible = np.asarray(eligible, dtype=bool)
    G = cosine_gram_fp64(X)
    per_token = []
    coh_vals, sink_hits = [], 0
    for i in range(n):
        if not (keep[i] and eligible[i]):
            continue
        lo = 0 if window is None else max(0, i - window)
        cand = [j for j in range(lo, i) if keep[j] and eligible[j]]   # strictly-prior, eligible
        if causal is False:
            cand = [j for j in range(n) if j != i and keep[j] and eligible[j]]
        if len(cand) < m_min:
            continue
        cand = np.asarray(cand)
        cos = G[i, cand]
        best = int(cand[np.argmax(cos)])                 # np.argmax returns first max = smallest index
        nn_cos = float(G[i, best])
        per_token.append((i, nn_cos, best))
        coh_vals.append(nn_cos)
        if best == sink_index:
            sink_hits += 1
    if not coh_vals:
        return {"NNC": float("nan"), "f_sink": float("nan"), "per_token": per_token, "n_scored": 0}
    return {
        "NNC": float(np.mean(coh_vals)),
        "f_sink": float(sink_hits / len(coh_vals)),
        "per_token": per_token,
        "n_scored": len(coh_vals),
    }
