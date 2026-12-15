"""PATH B runner: the sink-as-actively-maintained-pinning-field causal centerpiece.

>10 min on strong-sink models, GPU. Per core model, per domain, >=200 prompts,
bootstrap CIs, fp32 geometry accumulation. Never averages across architectures.

Produces, per model:
  preflight : locate the sink token per family — do NOT assume position 0.
  B1        : ACTIVE MAINTENANCE — ablate the sink ONCE at several depths (>=origin); measure the
              one-block restoration fraction R_k(ell)=sink_rms_ablated(ell+k)/baseline(ell+k), k=1..3.
              R_1~1 = the model regenerates the massive activation in one block => actively maintained.
  B2        : WINDOW RELEASE (the causal test free of the broken-vs-released confound) — suppress the sink for a window of w layers
              from origin (dose 0), measure perplexity (<=10% guardrail) and the paired content-
              geometry response (dK, dE_dir, dPR_dir) at the window trailing edge vs baseline, bootstrap
              CI. Report w* = largest window still inside the guardrail and dK(w*). Plus the full
              content-K depth profile under w* vs baseline (where the release lives + downstream healing).

Cross-model regression is a separate analysis over these per-model JSONs.

Config: env/argv. SMOKE=1 -> gpt2 only, N=16, prose only (CPU-runnable validation).
Incremental per-model save to results/stage4_pathB_<tag>_v001.json (resumable: skips existing).
"""
import sys, os, json, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "observables"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
import warnings; warnings.filterwarnings("ignore")
from intervention import InterventionAdapter, GUARDRAIL_PPL_FRAC
from geometry import cluster_count, directional_energy, content_token_mask
from depth_profiles import pr_fast     # eigh-Gram PR: IDENTICAL to participation_ratio, ~200x faster
from build_prompts import load_prompts

RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "results")

# per-model config (sink dims + origin/ME layer from results/stage2_depth_profiles_*_v001.json)
MODELS = [
    dict(tag="gpt2medium", name="gpt2-medium",             family="gpt2",     origin=4,  dims=[268, 238, 580, 265],  n_layers=24),
    dict(tag="pythia14b",  name="EleutherAI/pythia-1.4b",  family="gpt_neox", origin=21, dims=[1317, 1211, 1514, 608], n_layers=24),
    dict(tag="Llama321B",  name="meta-llama/Llama-3.2-1B", family="llama",    origin=2,  dims=[400, 698, 2029, 1159], n_layers=16),
    dict(tag="Qwen38B",    name="Qwen/Qwen3-8B",           family="qwen3",    origin=7,  dims=[2276, 233, 1838, 4081], n_layers=36),
    dict(tag="Llama318B",  name="meta-llama/Llama-3.1-8B", family="llama",    origin=2,  dims=[788, 1384, 4062, 290], n_layers=32),
]
NFIX = 64
N_BOOT = 1000
MAX_TOKENS = 256      # fixed effective context: matches the depth-profile slice (length-confound control);
                      # bounds residual RAM on high-max-ctx models (Qwen3 max_ctx=40k) and ~8x speedup


def content_geom(res, L):
    H = res[L]; cidx = np.where(content_token_mask(H))[0][:NFIX]
    if len(cidx) < 16:
        return None
    Hc = H[cidx]
    return dict(K=cluster_count(Hc, n_min=8)["K_star"],
                E_dir=directional_energy(Hc),
                PR_dir=pr_fast(Hc, center=True, unit=True))       # == participation_ratio(view=DIR,center=True)


def sink_rms(res, L, dims, tok):
    return float(np.sqrt(np.mean(res[L][tok, dims] ** 2)))


def bootci(arr, seed=0):
    a = np.asarray([x for x in arr if x is not None and np.isfinite(x)], dtype=float)
    if len(a) == 0:
        return dict(mean=None, lo=None, hi=None, n=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    m = a[idx].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return dict(mean=float(a.mean()), lo=float(lo), hi=float(hi), n=int(len(a)))


def preflight_sink_token(ad, prompts, dims, origin, n_probe=8):
    """Locate the token carrying the massive activation at the origin layer.
    Returns (best_pos, rms_by_pos_head) — best_pos is the argmax-|.| position on `dims` at origin."""
    ad.set_dose(1.0)
    acc = None
    for p in prompts[:n_probe]:
        res, _ = ad.residuals(p)
        H = res[origin]                       # [seq, d]
        r = np.sqrt(np.mean(H[:, dims] ** 2, axis=1))   # per-position rms on outlier dims
        head = r[:8]
        acc = head if acc is None else acc + (head if len(head) == len(acc) else acc * 0)
    acc = acc / max(1, min(n_probe, len(prompts)))
    best = int(np.argmax(acc))
    return best, [float(x) for x in acc]


def run_model(cfg, N, domains, device, dtype):
    out = dict(model=cfg["name"], tag=cfg["tag"], family=cfg["family"], origin=cfg["origin"],
               n_layers=cfg["n_layers"], sink_dims=cfg["dims"], nfix=NFIX, n_prompts=N,
               guardrail_ppl_frac=GUARDRAIL_PPL_FRAC, n_boot=N_BOOT, domains={})
    ad = InterventionAdapter(cfg["name"], cfg["family"], cfg["dims"], cfg["origin"],
                             device=device, dtype=dtype)
    ad.max_ctx = min(ad.max_ctx, MAX_TOKENS)     # fixed effective context (see MAX_TOKENS)
    out["max_tokens"] = ad.max_ctx
    origin, nL, dims = cfg["origin"], cfg["n_layers"], cfg["dims"]
    layers = list(range(0, nL + 1))
    # ---- preflight: locate sink token ----
    probe = load_prompts(["prose"])["prose"][:8]
    best_pos, rms_head = preflight_sink_token(ad, probe, dims, origin)
    ad.sink_token = best_pos
    out["sink_token"] = best_pos
    out["sink_token_is_pos0"] = bool(best_pos == 0)
    out["preflight_rms_by_pos"] = rms_head
    # B1 ablation depths: origin, +1/3, +2/3 of the way to the top, and near-top (dedup, need ell+1<=nL)
    span = nL - origin
    depths = sorted(set(d for d in [origin, origin + span // 3, origin + 2 * span // 3, nL - 1]
                        if origin <= d <= nL - 1))
    out["b1_ablation_depths"] = depths
    Wmax = min(12, nL - origin)              # window can't exceed remaining depth
    out["Wmax"] = Wmax

    for dom in domains:
        prompts = load_prompts([dom])[dom][:N]
        # ---- BASELINE (dose 1): content geom + sink rms, all layers, per prompt ----
        ad.set_dose(1.0); ad.set_window(1)
        base_geom = {L: [] for L in layers}          # list of dict per prompt (or None)
        base_sink = {L: [] for L in layers}
        base_ppl = []
        for p in prompts:
            res, ppl, _ = ad.forward_all(p)
            base_ppl.append(ppl)
            for L in layers:
                base_geom[L].append(content_geom(res, L))
                base_sink[L].append(sink_rms(res, L, dims, best_pos))
        bp = float(np.mean(base_ppl))

        # ---- B1: active maintenance (ablate once at each depth) ----
        b1 = {}
        for ell in depths:
            ad.set_dose(0.0); ad.set_ablate_once_at(ell)
            frac = {k: [] for k in (1, 2, 3)}
            for i, p in enumerate(prompts):
                res, _ = ad.residuals(p)
                for k in (1, 2, 3):
                    if ell + k <= nL:
                        b = base_sink[ell + k][i]
                        frac[k].append(sink_rms(res, ell + k, dims, best_pos) / b if b else None)
            b1[ell] = {f"restore_frac_L+{k}": bootci(frac[k], seed=ell * 10 + k) for k in (1, 2, 3)}
        # ---- B2: window release sweep ----
        b2 = {}
        for w in range(1, Wmax + 1):
            Lread = origin + w
            if Lread > nL:
                break
            ad.set_dose(0.0); ad.set_window(w)
            ppl = []; dK = []; dE = []; dPR = []
            for i, p in enumerate(prompts):
                res, pp, _ = ad.forward_all(p)
                ppl.append(pp)
                g = content_geom(res, Lread); b = base_geom[Lread][i]
                if g and b:
                    dK.append(g["K"] - b["K"]); dE.append(g["E_dir"] - b["E_dir"]); dPR.append(g["PR_dir"] - b["PR_dir"])
            incr = (float(np.mean(ppl)) - bp) / bp
            b2[w] = dict(read_L=Lread, ppl=float(np.mean(ppl)), ppl_incr=incr,
                         in_guardrail=bool(incr <= GUARDRAIL_PPL_FRAC),
                         dK=bootci(dK, seed=w), dE_dir=bootci(dE, seed=100 + w), dPR_dir=bootci(dPR, seed=200 + w))
        in_g = [w for w in b2 if b2[w]["in_guardrail"]]
        wstar = max(in_g) if in_g else None
        # ---- depth profile of content K under w* vs baseline (all layers) ----
        prof = None
        if wstar:
            ad.set_dose(0.0); ad.set_window(wstar)
            suppK = {L: [] for L in layers}
            for p in prompts:
                res, _ = ad.residuals(p)
                for L in layers:
                    g = content_geom(res, L)
                    suppK[L].append(g["K"] if g else None)
            prof = {L: dict(base_K=bootci([g["K"] if g else None for g in base_geom[L]], seed=300 + L),
                            supp_K=bootci(suppK[L], seed=400 + L)) for L in layers}
        out["domains"][dom] = dict(base_ppl=bp, b1=b1, b2=b2, wstar=wstar, prof_wstar_K=prof)
    ad.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="gpt2 only, N=16, prose only, CPU")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--domains", default="prose,code,technical")
    ap.add_argument("--models", default="all", help="comma of tags, or 'all'")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.smoke:
        args.n, args.domains, args.models, args.device = 16, "prose", "gpt2medium", "cpu"
    domains = args.domains.split(",")
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    tags = [m["tag"] for m in MODELS] if args.models == "all" else args.models.split(",")
    sfx = "_smoke" if args.smoke else ""

    for cfg in MODELS:
        if cfg["tag"] not in tags:
            continue
        path = os.path.join(RESULTS, f"stage4_pathB{sfx}_{cfg['tag']}_v001.json")
        if os.path.exists(path) and not args.smoke:
            print(f"[skip] {cfg['tag']} (exists: {path})"); continue
        print(f"[run] {cfg['tag']}  N={args.n}  domains={domains}  device={args.device}")
        res = run_model(cfg, args.n, domains, args.device, dtype)
        with open(path, "w") as f:
            json.dump(res, f, indent=2)
        # console summary
        st = res["domains"].get(domains[0], {})
        w = st.get("wstar")
        dk = st.get("b2", {}).get(w, {}).get("dK") if w else None
        r1 = res["domains"][domains[0]]["b1"].get(res["b1_ablation_depths"][0], {}).get("restore_frac_L+1", {})
        print(f"  saved {path}")
        print(f"  sink_token={res['sink_token']} (pos0={res['sink_token_is_pos0']})  "
              f"R_1@origin={r1.get('mean')}  w*={w}  dK(w*)={dk['mean'] if dk else None} "
              f"CI=[{dk['lo'] if dk else None},{dk['hi'] if dk else None}]")


if __name__ == "__main__":
    main()
