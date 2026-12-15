"""Retrieval U-shape vs CONTEXT LENGTH (the empirical core, independent of the beta_eff proxy).

For each model, sweep the number of KV pairs (=> context length in tokens) and, at each, measure the
retrieval profile at fixed normalized positions sigma in [0,1]. Extract U-shape metrics:
  primacy=acc(sigma=0), recency=acc(sigma=1), middle=mean accuracy at sigma 0.4, 0.5 and 0.6,
  dip=min(primacy, recency)-min_interior, argmin=location of interior minimum.
  Filler: iid/random-token filler and natural.
This characterizes HOW the U-shape changes as context grows -- the observable that distinguishes the
kinetic mechanism (specific 𝒮_t(sigma0) evolution) from structural explanations of position bias.

Saves results/stage5_ushape_<tag>_v001.json. --smoke: small (GPT-2, few pairs, CPU-ok on GPU).
"""
import sys, os, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import warnings; warnings.filterwarnings("ignore")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from retrieval_task import single_token_pool, build_prompt, retrieval_correct

SIGMAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def measure_profile(model, tok, device, pool, n_pairs, n_prompts, seed=0):
    rng = np.random.default_rng(seed)
    acc = {}; toklen = []
    for s in SIGMAS:
        tgt = int(round(s * (n_pairs - 1)))
        hits = 0
        for _ in range(n_prompts):
            prompt, cval, cands = build_prompt(rng, pool, n_pairs, tgt)
            if len(toklen) < 3:
                toklen.append(len(tok(prompt, add_special_tokens=False).input_ids))
            hits += retrieval_correct(model, tok, device, prompt, cval, cands)
        acc[s] = hits / n_prompts
    return acc, int(np.mean(toklen))


def ushape_metrics(acc):
    prim = acc[0.0]; rec = acc[1.0]
    interior = {s: acc[s] for s in SIGMAS if 0.0 < s < 1.0}
    mn_s = min(interior, key=interior.get); mn = interior[mn_s]
    mid = np.mean([acc[s] for s in (0.4, 0.5, 0.6)])
    return dict(primacy=prim, recency=rec, middle=float(mid), min_interior=float(mn),
                argmin=float(mn_s), dip=float(min(prim, rec) - mn),
                is_ushape=bool(prim > mid and rec > mid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-medium")
    ap.add_argument("--tag", default="gpt2medium")
    ap.add_argument("--pairs", default="10,25,60")     # each -> a context length
    ap.add_argument("--n_prompts", type=int, default=40)
    ap.add_argument("--fillers", default="iid,natural")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.pairs, args.n_prompts = "10,25", 20
    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    # sdpa (not eager): retrieval needs only the forward + last-token logits, and eager builds an
    # N x N score matrix per head -> OOM at 32k. sdpa is memory-efficient and numerically equivalent
    # for the argmax retrieval metric. (The short-context GPT-2 validation used eager; identical here.)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation="sdpa").eval().to(args.device)
    pairs = [int(x) for x in args.pairs.split(",")]
    out = dict(model=args.model, tag=args.tag, sigmas=SIGMAS, n_prompts=args.n_prompts, by_filler={})
    for filler in args.fillers.split(","):
        pool = single_token_pool(tok, filler, n_want=2500 if filler == "iid" else 400)
        rows = []
        for npair in pairs:
            if 2 * npair > len(pool):
                print(f"  [{filler}] pool {len(pool)} too small for {npair} pairs — skip"); continue
            acc, tl = measure_profile(model, tok, args.device, pool, npair, args.n_prompts)
            m = ushape_metrics(acc)
            rows.append(dict(n_pairs=npair, ctx_tokens=tl, chance=1.0 / npair,
                             acc={str(s): acc[s] for s in SIGMAS}, **m))
            print(f"  [{filler:7s}] pairs={npair:>4} ctx~{tl:>5}tok  prim={m['primacy']:.2f} "
                  f"mid={m['middle']:.2f} rec={m['recency']:.2f} dip={m['dip']:+.2f} argmin={m['argmin']:.1f} "
                  f"{'U' if m['is_ushape'] else '-'}")
        out["by_filler"][filler] = rows
    R = os.path.join(os.path.dirname(__file__), "..", "..", "results")
    path = os.path.join(R, f"stage5_ushape{'_smoke' if args.smoke else ''}_{args.tag}_v001.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
