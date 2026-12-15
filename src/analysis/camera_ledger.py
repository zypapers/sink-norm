"""One ledger of every per-model number the paper reports, assembled from saved results
only (CPU, no forward passes). Tables and figures read this ledger, so each paper number traces to one file.

Per model with a measurable sink (8 LayerNorm + OLMo-1 1B/7B + 5 RMSNorm):
  j            jump layer = first hidden state l with sink magnitude m(l) >= 0.5 max m (abrupt_jump_profile_v001; Gemma-2
               and OLMo-1 recomputed with the same rule from their saved baselines)
  prejump      m(j-1)/max m
  R_form       formed-sink restoration ratio = max(R1(j), R1(j+1)), full ablation of O, paper estimator (ratio of means)
               (stage7_mechanism_census_v002; Gemma-2 with BOS: rebuttal_bos_gemma2_2B; OLMo-1: rebuttal_olmo_regen)
  kappa075     write-back at dose 0.75 = share of the removed vector the stronger of blocks j, j+1 writes back
               (rebuttal_E1_summary: max over l in {j, j+1}); kappa0 the same at full ablation
  cos0         cosine of the rewritten outlier vector with the baseline one, full ablation, at the l of max kappa0
  attn_next0   attention content queries give position 0 in the next block, ablated/base, full ablation, same l
  attn_down0   the same pooled over every later block
  ppl075       perplexity change at dose 0.75 (at the l of max kappa075)
  width        restoration width (stage6_width_scorecard_v002; Gemma-2 with BOS and OLMo-1 from their runs)
  n_pre        run layers whose block precedes the jump (rebuttal_width_decomp_v001; OLMo-1 decomposed here, same rule)
  width_from_j run layers counted from the constructor block onward
  frag         relative perplexity increase when the sink is zeroed at formation (rebuttal_fragility_extend_v001)
  anchor       normalization anchoring (same file)
Writes results/camera_ledger_v001.json (never overwrites).
"""
import json, os
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
OUT = os.path.join(R, "camera_ledger_v001.json")
J = lambda f: json.load(open(os.path.join(R, f)))

META = {  # tag: (display, year, design, PE, checkpoint, BOS inserted, params)
    "gpt2medium": ("GPT-2", 2019, "seq-LN", "learned", "base", False, "355M"),
    "gptneo13B": ("GPT-Neo", 2021, "seq-LN", "learned", "base", False, "1.3B"),
    "opt13B": ("OPT", 2022, "seq-LN", "learned", "base", False, "1.3B"),
    "bloom17B": ("BLOOM", 2022, "seq-LN", "ALiBi", "base", False, "1.7B"),
    "gptj6B": ("GPT-J", 2021, "par-LN", "RoPE", "base", False, "6B"),
    "pythia14b": ("Pythia", 2023, "par-LN", "RoPE", "base", False, "1.4B"),
    "falcon7B": ("Falcon", 2023, "par-LN", "RoPE", "base", False, "7B"),
    "phi2": ("Phi-2", 2023, "par-LN", "RoPE", "base", False, "2.7B"),
    "olmo1B": ("OLMo-1", 2024, "np-LN", "RoPE", "base", False, "1B"),
    "olmo7B": ("OLMo-1", 2024, "np-LN", "RoPE", "base", False, "7B"),
    "Llama321B": ("Llama-3.2", 2024, "pre-RMS", "RoPE", "base", False, "1B"),
    "Llama318B": ("Llama-3.1", 2024, "pre-RMS", "RoPE", "base", False, "8B"),
    "mistral7B": ("Mistral", 2023, "pre-RMS", "RoPE", "base", True, "7B"),
    "Qwen38B": ("Qwen3", 2025, "pre-RMS+QK", "RoPE", "post-trained", False, "8B"),
    "gemma2_2B": ("Gemma-2", 2024, "sandwich-RMS", "RoPE", "base", True, "2B"),
    "olmo2_7B": ("OLMo-2", 2024, "post-RMS+QK", "RoPE", "base", False, "7B"),
}
LN = ["gpt2medium", "gptneo13B", "opt13B", "bloom17B", "gptj6B", "pythia14b", "falcon7B", "phi2", "olmo1B", "olmo7B"]
RMS = ["Llama321B", "Llama318B", "mistral7B", "Qwen38B", "gemma2_2B"]
CORE13 = [t for t in LN + RMS if not t.startswith("olmo")]


def jump(baseline):
    b = {int(k): v for k, v in baseline.items()}
    mx = max(b.values()); j = min(l for l, v in b.items() if v >= 0.5 * mx)
    return j, b[j - 1] / mx, mx


def decompose(R1, j, width_layers):
    """Same rule as rebuttal_width_decomp: R1(l) reads block l (output h_{l+1}). pre: l+1<j, constructor: l+1==j, restorer: l>=j."""
    pre = [l for l in width_layers if l + 1 < j]; con = [l for l in width_layers if l + 1 == j]
    return len(pre), len(width_layers) - len(pre)


def main():
    assert not os.path.exists(OUT), f"refusing to overwrite {OUT}"
    census = J("stage7_mechanism_census_v002.json")["census_maxR1_j_jplus1"]
    census["mistral7B"] = census.pop("mistral7B_withBOS")
    jumps = J("abrupt_jump_profile_v001.json")["models"]
    score = J("stage6_width_scorecard_v002.json")["per_model"]
    wd = J("rebuttal_width_decomp_v001.json")["per_model"]
    e1 = J("rebuttal_E1_summary_v001.json")["per_model"]
    frag = J("rebuttal_fragility_extend_v001.json")
    gem = J("rebuttal_bos_gemma2_2B_v001.json")
    rows = {}
    for t in LN + RMS:
        disp, year, design, pe, ckpt, bos, size = META[t]
        r = dict(tag=t, name=disp, size=size, year=year, design=design, pe=pe, checkpoint=ckpt, bos=bos,
                 norm="LN" if t in LN else "RMS")
        if t.startswith("olmo"):
            o = J(f"rebuttal_olmo_regen_{t}_v001.json")
            j, pj, mx = jump(o["baseline_sink_rms"])
            assert j == o["jump_j"]
            R1 = {int(k): v for k, v in o["R1_by_layer"].items()}
            # width run = contiguous R1>=0.5 run nearest formation (recover its layers from the saved profile)
            runs, cur = [], []
            for l in sorted(R1):
                if R1[l] >= 0.5: cur.append(l)
                elif cur: runs.append(cur); cur = []
            if cur: runs.append(cur)
            f = o["formation"]
            run = min(runs, key=lambda rr: min(abs(l - f) for l in rr))
            assert len(run) == o["width"], (t, run, o["width"])
            n_pre, from_j = decompose(R1, j, run)
            r.update(j=j, prejump=pj, peak=mx, R_form=o["census_maxR1_j_jplus1"], width=o["width"], n_pre=n_pre,
                     width_from_j=from_j, width_src=f"rebuttal_olmo_regen_{t}_v001.json", run_layers=run)
        elif t == "gemma2_2B":
            j, pj, mx = jump(gem["baseline_sink_rms"])
            assert j == gem["jump_j"]
            r.update(j=j, prejump=pj, peak=mx, R_form=gem["census_maxR1_j_jplus1"], width=gem["width"], n_pre=0,
                     width_from_j=0, width_src="rebuttal_bos_gemma2_2B_v001.json", run_layers=[],
                     note_no_bos=dict(width=score[t]["width_locked"], jump=jumps[t]["jump_layer"],
                                      prejump=jumps[t]["prejump_frac"], peak=jumps[t]["max"]))
        else:
            r.update(j=jumps[t]["jump_layer"], prejump=jumps[t]["prejump_frac"], peak=jumps[t]["max"], R_form=census[t],
                     width=score[t]["width_locked"], n_pre=wd[t]["n_pre"], width_from_j=wd[t]["width_from_constructor"],
                     width_src="stage6_width_scorecard_v002.json; rebuttal_width_decomp_v001.json")
        pa = J(f"rebuttal_partial_ablation_{t}_v001.json")["summary"]
        l_best0 = max((int(k.split("|")[0][2:]) for k in pa if k.endswith("dose=0.0")),
                      key=lambda l: pa[f"l={l}|dose=0.0"]["kappa"]["mean"])
        l_best075 = max((int(k.split("|")[0][2:]) for k in pa if k.endswith("dose=0.75")),
                        key=lambda l: pa[f"l={l}|dose=0.75"]["kappa"]["mean"])
        g0 = pa[f"l={l_best0}|dose=0.0"]; g75 = pa[f"l={l_best075}|dose=0.75"]
        doses = ["0.75", "0.5", "0.25", "0.1", "0.0"]
        ls = sorted({int(k.split("|")[0][2:]) for k in pa})
        kmax = {d: max(pa[f"l={l}|dose={d}"]["kappa"]["mean"] for l in ls) for d in doses}
        if t in e1:   # same definition as rebuttal_E1_summary (max over l in {j, j+1}); check where it exists
            assert all(abs(kmax[d] - e1[t]["kappa_max"][f"dose={d}"]) < 1e-12 for d in doses), t
        r.update(kappa075=kmax["0.75"], kappa0=kmax["0.0"], kappa_by_dose=kmax, kappa_in_E1=t in e1,
                 cos0=g0["cos_O"]["mean"], attn_next0=g0["attn_next"]["mean"], attn_down0=g0["attn_down"]["mean"],
                 l_best0=l_best0, ppl075=g75["ppl_frac"]["mean"], l_best075=l_best075,
                 ppl075_all={l: pa[f"l={l}|dose=0.75"]["ppl_frac"]["mean"] for l in (r["j"], r["j"] + 1)
                             if f"l={l}|dose=0.75" in pa})
        assert abs(r["kappa0"] - g0["kappa"]["mean"]) < 1e-9 and abs(r["kappa075"] - g75["kappa"]["mean"]) < 1e-9
        fr = frag["merged_rows"].get(t)
        if fr:
            r.update(frag=fr["fragility"], anchor=fr["norm_anchor"], base_ppl=fr["base_ppl"])
        rows[t] = r
    rows["olmo2_7B"] = dict(tag="olmo2_7B", name="OLMo-2", size="7B", year=2024, design="post-RMS+QK", pe="RoPE",
                            checkpoint="base", bos=False, norm="RMS", sink=False)

    # summary statistics quoted in the text
    ln13 = [t for t in CORE13 if t in LN]; rms13 = [t for t in CORE13 if t in RMS]
    S = dict(
        R_form_LN_range_core=[min(rows[t]["R_form"] for t in ln13 if t != "gptj6B"),
                              max(rows[t]["R_form"] for t in ln13 if t != "gptj6B")],
        R_form_gptj=rows["gptj6B"]["R_form"],
        R_form_RMS_max=max(rows[t]["R_form"] for t in rms13),
        R_form_RMS_max_excl_gemma=max(rows[t]["R_form"] for t in rms13 if t != "gemma2_2B"),
        kappa075_LN_range_core=[min(rows[t]["kappa075"] for t in ln13), max(rows[t]["kappa075"] for t in ln13)],
        kappa0_LN_range_core=[min(rows[t]["kappa0"] for t in ln13), max(rows[t]["kappa0"] for t in ln13)],
        kappa_RMS_absmax_excl_gemma=max(abs(v) for t in rms13 if t != "gemma2_2B" for v in rows[t]["kappa_by_dose"].values()),
        cos0_LN_range_core=[min(rows[t]["cos0"] for t in ln13), max(rows[t]["cos0"] for t in ln13)],
        attn_next0_LN={t: rows[t]["attn_next0"] for t in LN},
        attn_down0_LN={t: rows[t]["attn_down0"] for t in LN},
        prejump_core13=dict(median=float(np.median([rows[t]["prejump"] for t in CORE13])),
                            max_excl_gemma=max(rows[t]["prejump"] for t in CORE13 if t != "gemma2_2B"),
                            gemma=rows["gemma2_2B"]["prejump"]),
        n_pre_LN_total=sum(rows[t]["n_pre"] for t in ln13), width_LN_total=sum(rows[t]["width"] for t in ln13),
        width_from_j_LN={t: rows[t]["width_from_j"] for t in ln13},
        width_from_j_RMS={t: rows[t]["width_from_j"] for t in rms13},
        ppl075_RMS={t: rows[t]["ppl075"] for t in RMS},
        correlations=frag["correlations"],
        E4=dict(LN=J("rebuttal_E4_summary_v001.json")["LN_census_range_all_k"],
                RMS=J("rebuttal_E4_summary_v001.json")["RMS_census_range_all_k"],
                LN_class_flips=J("rebuttal_E4_summary_v001.json")["LN_class_flips"]),
    )
    out = dict(_meta=dict(desc=__doc__, script="src/analysis/camera_ledger.py"), models=rows, summary=S)
    json.dump(out, open(OUT, "w"), indent=1)
    for t, r in rows.items():
        if r.get("sink") is False: print(t, "no sink"); continue
        print(f"{t:11s} j={r['j']:2d} pre={r['prejump']:.3f} Rf={r['R_form']:.4f} k75={r['kappa075']:+.3f} "
              f"k0={r['kappa0']:+.3f} cos={r['cos0']:+.2f} aN={r['attn_next0']:.2f} aD={r['attn_down0']:.2f} "
              f"ppl75={r['ppl075']:+.3f} w={r['width']} pre={r['n_pre']} fromj={r['width_from_j']} frag={r.get('frag')}")
    print(json.dumps(S, indent=0, default=float)[:3000])


if __name__ == "__main__":
    main()
