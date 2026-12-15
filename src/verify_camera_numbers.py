"""Re-derive every number the paper states (body, figures, tables) from
results/ and check it against the printed value at the printed precision. Exits non-zero on any mismatch.
Numbers from scripts/camera_runs.sh are checked through results/camera_fill_summary_v001.json.
Usage: python3 src/verify_camera_numbers.py
"""
import json, os, sys
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
J = lambda f: json.load(open(os.path.join(R, f)))
L = J("camera_ledger_v001.json"); M = L["models"]; S = L["summary"]
LN8 = ["gpt2medium", "gptneo13B", "opt13B", "bloom17B", "gptj6B", "pythia14b", "falcon7B", "phi2"]
RMS5 = ["Llama321B", "Llama318B", "mistral7B", "Qwen38B", "gemma2_2B"]
LN10 = LN8 + ["olmo1B", "olmo7B"]
fails, n = [], 0


def check(label, printed, value, tol):
    global n
    n += 1
    ok = abs(printed - value) <= tol
    print(f"[{'ok' if ok else 'FAIL'}] {label}: paper {printed}  derived {value:.6g}")
    if not ok:
        fails.append(label)


def pct(x): return 100 * x


# --- counts -------------------------------------------------------------------------------------------------
check("models with a sink", 15, len(LN10) + len(RMS5), 0)
check("models total", 16, len(M), 0)
check("LN with R_f>=0.5", 9, sum(M[t]["R_form"] >= 0.5 for t in LN10), 0)
check("RMS with R_f<0.004", 4, sum(M[t]["R_form"] < 0.004 for t in RMS5), 0)
check("designs", 6, len({M[t]["design"].replace("+QK", "") for t in M} - {"pre-RMS"}) + 1, 0)
check("year min", 2019, min(M[t]["year"] for t in M), 0)
check("year max", 2025, max(M[t]["year"] for t in M), 0)
check("LN year max", 2024, max(M[t]["year"] for t in LN10), 0)
check("RMS year min", 2023, min(M[t]["year"] for t in RMS5), 0)

# --- formation ----------------------------------------------------------------------------------------------
pre = [M[t]["prejump"] for t in LN10 + RMS5 if t != "gemma2_2B"]
check("prejump max % (37)", 37, pct(max(pre)), 0.5)
check("prejump median % (3)", 3, pct(float(np.median(pre))), 0.5)
check("Gemma prejump % (47)", 47, pct(M["gemma2_2B"]["prejump"]), 0.5)
gb = {int(k): v for k, v in J("rebuttal_bos_gemma2_2B_v001.json")["baseline_sink_rms"].items()}
grow = sum(1 for l in range(1, max(gb) + 1) if gb[l] > gb[l - 1])
print(f"[info] Gemma-2 (BOS) blocks that increase the sink: {grow} (paper: 'more than 20')")
check("Gemma growing blocks > 20", 1, float(grow > 20), 0)

# --- formed-sink restoration --------------------------------------------------------------------------------
rf_ok = sorted(M[t]["R_form"] for t in LN10 if t != "gptj6B")
check("LN R_f min (0.54)", 0.54, rf_ok[0], 0.005); check("LN R_f max (3.04)", 3.04, rf_ok[-1], 0.005)
check("GPT-J R_f (0.37)", 0.37, M["gptj6B"]["R_form"], 0.005)
check("RMS4 R_f max % (0.3)", 0.3, pct(max(M[t]["R_form"] for t in RMS5 if t != "gemma2_2B")), 0.05)
check("Gemma R_f % (2.7)", 2.7, pct(M["gemma2_2B"]["R_form"]), 0.05)
check("E4 LN min (0.24)", 0.24, S["E4"]["LN"][0], 0.005); check("E4 LN max (3.79)", 3.79, S["E4"]["LN"][1], 0.005)
check("E4 RMS min (0.0002)", 0.0002, S["E4"]["RMS"][0], 0.00005); check("E4 RMS max (0.069)", 0.069, S["E4"]["RMS"][1], 0.0005)
c2 = J("stage7_mechanism_census_v002.json")
check("Llama post-formation write with sink (0.3)", 0.3, c2["llama_postformation_L2to3"]["full"], 0.05)
check("Llama post-formation write without (0.6)", 0.6, c2["llama_postformation_L2to3"]["ablated"], 0.05)
check("Llama-1B formed sink ~400", 400, M["Llama321B"]["peak"], 5)

# --- partial ablation ---------------------------------------------------------------------------------------
k75 = [M[t]["kappa075"] for t in LN8]
check("LN8 kappa.75 min % (6)", 6, pct(min(k75)), 0.5); check("LN8 kappa.75 max % (64)", 64, pct(max(k75)), 0.5)
check("OLMo-1B kappa.75 % (120)", 120, pct(M["olmo1B"]["kappa075"]), 0.5)
k0 = [M[t]["kappa0"] for t in LN8]
check("LN8 kappa0 min % (32)", 32, pct(min(k0)), 0.5); check("LN8 kappa0 max % (153)", 153, pct(max(k0)), 0.5)
cs = [M[t]["cos0"] for t in LN8]
check("LN8 cos min (0.87)", 0.87, min(cs), 0.005); check("LN8 cos max (1.00)", 1.00, max(cs), 0.005)
rk = max(abs(v) for t in RMS5 if t != "gemma2_2B" for v in M[t]["kappa_by_dose"].values())
check("RMS4 |kappa| max below 0.4%", 1, float(pct(rk) < 0.4), 0)
pq = [v for t in ("Llama321B", "Llama318B", "Qwen38B") for v in M[t]["ppl075_all"].values()]
check("Llama/Qwen ppl.75 min % (2.5)", 2.5, pct(min(pq)), 0.05); check("Llama/Qwen ppl.75 max % (6.3)", 6.3, pct(max(pq)), 0.05)
pm = list(M["mistral7B"]["ppl075_all"].values())
check("Mistral ppl.75 min % (43)", 43, pct(min(pm)), 0.5); check("Mistral ppl.75 max % (44)", 44, pct(max(pm)), 0.5)
check("Gemma kappa.75 % (10)", 10, pct(M["gemma2_2B"]["kappa075"]), 0.5)
check("Gemma kappa0 negative", 1, float(M["gemma2_2B"]["kappa0"] < 0), 0)
check("OLMo-7B kappa.75 % (5)", 5, pct(M["olmo7B"]["kappa075"]), 0.5)
check("OLMo-7B kappa0 % (51)", 51, pct(M["olmo7B"]["kappa0"]), 0.5)

# --- attention recovery -------------------------------------------------------------------------------------
hi = [M[t]["attn_next0"] for t in ("gpt2medium", "bloom17B", "falcon7B", "phi2")]
lo = [M[t]["attn_next0"] for t in ("gptneo13B", "opt13B", "gptj6B", "pythia14b", "olmo1B", "olmo7B")]
check("attn high min % (80)", 80, pct(min(hi)), 0.5); check("attn high max % (106)", 106, pct(max(hi)), 0.5)
check("attn low min % (2)", 2, pct(min(lo)), 0.5); check("attn low max % (14)", 14, pct(max(lo)), 0.5)
ra = [M[t]["attn_next0"] for t in RMS5]
check("RMS attn min % (0)", 0, pct(min(ra)), 0.5); check("RMS attn max % (95)", 95, pct(max(ra)), 0.5)
dn = [M[t]["attn_down0"] for t in LN10 if t != "olmo7B"]
check("LN pooled attn min % (48)", 48, pct(min(dn)), 0.5); check("LN pooled attn max % (110)", 110, pct(max(dn)), 0.5)
check("OLMo-7B pooled attn % (5)", 5, pct(M["olmo7B"]["attn_down0"]), 0.5)
dr = [M[t]["attn_down0"] for t in RMS5]
check("RMS pooled attn min % (3)", 3, pct(min(dr)), 0.5); check("RMS pooled attn max % (85)", 85, pct(max(dr)), 0.5)

# --- year match ---------------------------------------------------------------------------------------------
for t, v in (("pythia14b", 0.97), ("falcon7B", 1.21), ("phi2", 1.87), ("olmo1B", 3.04), ("olmo7B", 0.54)):
    check(f"{t} R_f", v, M[t]["R_form"], 0.005)
check("Mistral R_f (0.003)", 0.003, M["mistral7B"]["R_form"], 0.0005)
check("2024 RMS max R_f (0.027)", 0.027, max(M[t]["R_form"] for t in ("Llama321B", "Llama318B", "gemma2_2B")), 0.0005)

# --- width --------------------------------------------------------------------------------------------------
wl = [M[t]["width"] for t in LN10]; wr = [M[t]["width"] for t in RMS5]
check("LN width min (2)", 2, min(wl), 0); check("LN width max (7)", 7, max(wl), 0)
check("RMS width min (0)", 0, min(wr), 0); check("RMS width max (1)", 1, max(wr), 0)
check("LN8 pre-formation run layers (17)", 17, S["n_pre_LN_total"], 0); check("LN8 run layers (36)", 36, S["width_LN_total"], 0)
fj = [M[t]["width_from_j"] for t in LN8]
check("LN8 from-constructor min (1)", 1, min(fj), 0); check("LN8 from-constructor max (4)", 4, max(fj), 0)
check("GPT-Neo from-constructor (1)", 1, M["gptneo13B"]["width_from_j"], 0); check("GPT-J from-constructor (1)", 1, M["gptj6B"]["width_from_j"], 0)
check("OLMo-1B width (2)", 2, M["olmo1B"]["width"], 0)
check("OLMo-7B width (6)", 6, M["olmo7B"]["width"], 0); check("OLMo-7B pre-constructor (5)", 5, M["olmo7B"]["n_pre"], 0)
E4w = J("rebuttal_E4_summary_v001.json")["per_model"]   # widths at |O| in {1,2,3,4,8}
neo = list(E4w["gptneo13B"]["width"].values())
check("E4 GPT-Neo width min over |O| (1)", 1, min(neo), 0); check("E4 GPT-Neo width max over |O| (7)", 7, max(neo), 0)
rms_w = [w for r in E4w.values() if r["norm"] == "RMS" for w in r["width"].values()]
check("E4 RMS widths min over |O| (0)", 0, min(rms_w), 0); check("E4 RMS widths max over |O| (1)", 1, max(rms_w), 0)
ln_rows = [r for r in E4w.values() if r["norm"] == "LN"]
check("E4 most LN widths vary with |O| (7 of 8)", 1, float(sum(len(set(r["width"].values())) > 1 for r in ln_rows) > len(ln_rows) / 2), 0)

# --- constructors, decomposition, zero-input write ----------------------------------------------------------
scan = J("stage4_ignition_scan_v001.json")
seed = [scan[t]["R1_by_layer"][str(M[t]["j"] - 1)] for t in ("Llama321B", "Llama318B")]
seed.append(J("mistral_bos_remeasure_v001.json")["R1_by_layer"][str(M["mistral7B"]["j"] - 1)])
check("RMS constructor from seed min (0.91)", 0.91, min(seed), 0.005); check("... max (1.01)", 1.01, max(seed), 0.005)
check("Qwen3 constructor (0.07)", 0.07, scan["Qwen38B"]["R1_by_layer"][str(M["Qwen38B"]["j"] - 1)], 0.005)
g = c2["gate_decomposition_gpt2_L4to5"]
check("GPT-2 restorer with sink (44)", 44, g["full_sink_present"], 0.5)
check("GPT-2 restorer ablated (1809)", 1809, g["ablated_content_only"], 0.5)
check("GPT-2 restorer mass moved (576)", 576, g["mass_moved_offdim"], 0.5)
check("GPT-2 zero-input write % (77)", 77, pct(c2["zero_input_write"]["gpt2_fraction"]), 0.5)
check("Prop1 multi-O identity rel. error < 1e-10", 1, float(max(J("prop1_multi_verify_v001.json")["max_rel_err_rms"],
                                                                 J("prop1_multi_verify_v001.json")["max_rel_err_ln"]) < 1e-10), 0)
lc = J("lemma_cO_ratio_v001.json")
print("[info] lemma_cO_ratio keys:", list(lc)[:8])

# --- fragility ----------------------------------------------------------------------------------------------
fr = S["correlations"]
check("rho restoration-damage (-0.80)", -0.80, fr["census_vs_logfrag_all"]["rho"], 0.005)
check("CI lo (-0.94)", -0.94, fr["census_vs_logfrag_all"]["ci95"][0], 0.005)
check("CI hi (-0.45)", -0.45, fr["census_vs_logfrag_all"]["ci95"][1], 0.005)
check("p (0.001)", 0.001, fr["census_vs_logfrag_all"]["p"], 0.0005)
check("n (13)", 13, fr["census_vs_logfrag_all"]["n"], 0)
check("rho anchoring (0.42)", 0.42, fr["anchor_vs_logfrag_all"]["rho"], 0.005)
check("anchoring CI lo (-0.18)", -0.18, fr["anchor_vs_logfrag_all"]["ci95"][0], 0.005)
check("anchoring CI hi (0.83)", 0.83, fr["anchor_vs_logfrag_all"]["ci95"][1], 0.005)
check("Llama-8B damage ratio > 1e5", 1, float(M["Llama318B"]["frag"] + 1 > 1e5), 0)
check("GPT-2 damage ratio ~1", 1.0, M["gpt2medium"]["frag"] + 1, 0.005)

# --- limitations --------------------------------------------------------------------------------------------
mb = J("mistral_bos_remeasure_v001.json")
print("[info] mistral_bos_remeasure comparison:", json.dumps(mb.get("comparison"))[:300])
gbos = J("rebuttal_bos_gemma2_2B_v001.json")["base_ppl_16prose"]
check("Gemma ppl no BOS (1149)", 1149, gbos["no_bos"], 0.5); check("Gemma ppl with BOS (21)", 21, gbos["with_bos"], 0.5)
check("OLMo-7B main sink layer (16)", 16, M["olmo7B"]["j"], 0)

# --- kinetic (bound constant) -----------------------------------------------------------------
kp = J("camera_kinetic_proxy_gpt2medium_v001.json")
check("3-sqrt3 bound (1.27)", 1.27, kp["bound_C_univ"], 0.005)

# --- camera runs (scripts/camera_runs.sh) -> results/camera_fill_summary_v001.json ----------------------------
FS = J("camera_fill_summary_v001.json"); BP = FS["bridge_per_model"]; SINK = LN10 + RMS5
full = [t for t in SINK if BP[t]["mass_tok0_frac"] == 1 and BP[t]["attn_tok0_frac"] == 1]
check("bridge prompts (24)", 24, min(BP[t]["n_prompts"] for t in BP), 0)
check("both at position 0 on every prompt (11 of 15)", 11, len(full), 0)
check("sink models (15)", 15, len(SINK), 0)
off = lambda t: round(24 * (1 - BP[t]["attn_tok0_frac"]))
check("Phi-2 sink on later token (8)", 8, off("phi2"), 0); check("OLMo-1B sink on later token (6)", 6, off("olmo1B"), 0)
check("... largest activation on that same token: Phi-2 agree all", 1.0, BP["phi2"]["mass_eq_attn_frac"], 0)
for tg in ("phi2", "olmo1B"):                      # every prompt with the sink off position 0 has mass on the same token
    rows = J(f"camera_sink_bridge_{tg}_v001.json")["rows"]
    check(f"{tg}: off-0 sink prompts carry the largest activation", 1, float(all(r["mass_tok"] == r["attn_tok"] for r in rows if r["attn_tok"] != 0)), 0)
for tg, k in (("olmo1B", 3), ("Qwen38B", 2), ("mistral7B", 7)):
    rows = J(f"camera_sink_bridge_{tg}_v001.json")["rows"]
    check(f"{tg}: sink at 0 but largest activation elsewhere ({k})", k, sum(r["attn_tok"] == 0 and r["mass_tok"] != 0 for r in rows), 0)
mrows = J("camera_sink_bridge_mistral7B_v001.json")["rows"]
mr = [r["mass_ratio"] for r in mrows if r["mass_tok"] != 0]
check("Mistral off-0 ratio min (2.4)", 2.4, min(mr), 0.05); check("Mistral off-0 ratio max (3.3)", 3.3, max(mr), 0.05)
bs = FS["bridge_sink_models"]
check("median ratio min (4.7, GPT-Neo)", 4.7, bs["mass_ratio_med_min"], 0.05); check("argmin GPT-Neo", 1, float(bs["argmin_mass_ratio"] == "gptneo13B"), 0)
check("median ratio max (1020, Llama-1B)", 1020, bs["mass_ratio_med_max"], 0.5); check("argmax Llama-1B", 1, float(bs["argmax_mass_ratio"] == "Llama321B"), 0)
o2 = FS["bridge_olmo2"]
check("OLMo-2 ratio (3.5)", 3.5, o2["mass_ratio_med"], 0.05); check("OLMo-2 never on first token", 0.0, o2["mass_tok0_frac"], 0)
check("OLMo-2 never on most-attended", 0.0, o2["mass_eq_attn_frac"], 0); check("OLMo-2 first most attended % (46)", 46, pct(o2["attn_tok0_frac"]), 0.5)
check("attention sink at 0 on every prompt (13 of 15)", 13, sum(BP[t]["attn_tok0_frac"] == 1 for t in SINK), 0)
check("largest activation on 0 on most prompts, every sink model", 1, float(min(BP[t]["mass_tok0_frac"] for t in SINK) > 0.5), 0)
G = FS["cutoff_grid"]
for tau, k in (("20", 5), ("25", 5), ("30", 5), ("35", 4), ("40", 4), ("45", 3)):
    check(f"raw non-monotone at {tau} deg ({k})", k, G["raw"][tau]["n_nonmonotone"], 0)
check("GPT-2 is the one failing at 35/40", 1, float(set(["gpt2medium"]) == set(["gpt2medium", "pythia14b", "Llama321B", "Llama318B", "Qwen38B"]) - set(G["raw"]["35"]["nonmonotone_models"]) == set(["gpt2medium", "pythia14b", "Llama321B", "Llama318B", "Qwen38B"]) - set(G["raw"]["40"]["nonmonotone_models"])), 0)
check("projected (k=4) non-monotone at every cutoff (5)", 5, min(G["proj_k4"][tau]["n_nonmonotone"] for tau in G["proj_k4"]), 0)
for tau, k in (("30", 4), ("40", 2), ("45", 0)):
    check(f"projected net rise at {tau} deg ({k})", k, 5 - G["proj_k4"][tau]["n_net_decrease"], 0)
check("tau30 reproduces the depth profiles exactly", 0.0, max(max(v.values()) for v in FS["cutoff_tau30_reproduces_stage2"].values()), 0)
for tg, sub, allv in (("phi2", 2.04, 1.87), ("olmo1B", 3.06, 3.04)):     # per-prompt R_f check (Setup)
    PP = J(f"camera_perprompt_rf_{tg}_v001.json")
    check(f"{tg} R_f sink-at-0 prompts ({sub})", sub, PP["R_f"]["sink_at_0"], 0.005)
    check(f"{tg} R_f all prompts ({allv})", allv, PP["R_f"]["all"], 0.005)
    check(f"{tg} per-prompt rerun reproduces saved R_f", PP["R_f_saved"], PP["R_f"]["all"], 1e-6)
    check(f"{tg} R_f all equals ledger", M[tg]["R_form"], PP["R_f"]["all"], 1e-4)
# --- further checks -------------------------------------------------------------------------
scan4 = J("stage4_ignition_scan_v001.json"); mbr = J("mistral_bos_remeasure_v001.json")
def zone_ratios(tg):
    src = mbr if tg == "mistral7B" else (J("rebuttal_bos_gemma2_2B_v001.json") if tg == "gemma2_2B" else scan4[tg])
    b = {int(k): v for k, v in src["baseline_sink_rms"].items()}; jj = M[tg]["j"]
    return [b[l + 1] / b[l] for l in (jj, jj + 1)]
dev4 = max(abs(r - 1) for tg in ("Llama321B", "Llama318B", "mistral7B", "Qwen38B") for r in zone_ratios(tg))
check("RMS4 sink magnitude change across zone < 0.001%", 1, float(pct(dev4) < 0.001), 0)
gz = zone_ratios("gemma2_2B")
check("Gemma growth per block ~10% (min)", 10, pct(min(gz) - 1), 1.0); check("Gemma growth per block ~10% (max)", 10, pct(max(gz) - 1), 1.0)
mono = all(all(M[tg]["kappa_by_dose"][a] <= M[tg]["kappa_by_dose"][b] for a, b in (("0.75", "0.5"), ("0.5", "0.25"), ("0.25", "0.1"))) for tg in LN10)
check("LN write-back grows up to 90% removal, all 10", 1, float(mono), 0)
check("outlier-size sweep models (13)", 13, len(J("rebuttal_E4_summary_v001.json")["per_model"]), 0)
check("outlier-size sweep excludes OLMo-1", 1, float(not ({"olmo1B", "olmo7B"} & set(J("rebuttal_E4_summary_v001.json")["per_model"]))), 0)
check("RMS4 |write-back| < 0.4% at every dose", 1, float(max(abs(v) for tg in ("Llama321B", "Llama318B", "mistral7B", "Qwen38B") for v in M[tg]["kappa_by_dose"].values()) < 0.004), 0)
from scipy.stats import spearmanr
tro = [r for r in J("stage6_tradeoff_v001.json") if r["tag"] != "gemma2_2B"]
check("anchoring-spread models without legacy Gemma (9)", 9, len(tro), 0)
check("anchoring-spread Spearman (0.00)", 0.00, spearmanr([r["norm_anchor"] for r in tro], [r["PR_dir"] for r in tro])[0], 0.005)
KN = FS["kinetic"]
check("beta_eff min (10.6, GPT-2)", 10.6, KN["beta_eff_min"], 0.05); check("beta_eff max (2318, Pythia)", 2318, KN["beta_eff_max"], 0.5)
check("argmax beta Pythia", 1, float(KN["argmax_beta_eff_max"] == "pythia14b"), 0)
check("beta min is GPT-2", 1, float(min(KN["per_model"], key=lambda t: KN["per_model"][t]["beta_min"]) == "gpt2medium"), 0)
check("sup a_n >= 3.5e4 (stated floor not above the min)", 1, float(KN["sup_a_n_min"] >= 3.5e4), 0)
check("t <= 3.6e-5 (stated bound not below the max t)", 1, float(3.6e-5 >= KN["t_max"] and KN["t_max"] > 3.5e-5), 0)
# --- Limitations + Conclusion round (2026-12-14) ------------------------------------------------------------
# R_1(l) = ablated / baseline sink RMS at h_{l+1} (diag_ignition_scan.py), so ablated output / peak = R_1 * baseline(l+1) / peak
def late(src, blocks):
    b = {int(k): v for k, v in src["baseline_sink_rms"].items()}; pk = max(b.values())
    return [(src["R1_by_layer"][str(l)], b[l + 1] / pk) for l in blocks]
ml = late(mbr, (29, 30, 31)); ql = late(scan4["Qwen38B"], (34, 35))
check("late R_1 min (0.63, Mistral/Qwen3)", 0.63, min(r for r, _ in ml + ql), 0.005)
check("late R_1 max (2.03, Qwen3)", 2.03, max(r for r, _ in ml + ql), 0.005)
check("late baseline output min % (45)", 45, pct(min(f for _, f in ml + ql)), 0.5)
check("late baseline output max % (100)", 100, pct(max(f for _, f in ml + ql)), 0.5)
check("Mistral/Qwen3 late blocks are the last 3 / last 2", 1, float(mbr["n_layers"] == 32 and len(scan4["Qwen38B"]["R1_by_layer"]) + 1 == 36), 0)
l1 = late(scan4["Llama321B"], (15,))[0]; l8 = late(scan4["Llama318B"], (31,))[0]
check("Llama final blocks are the last block", 1, float(max(map(int, scan4["Llama321B"]["R1_by_layer"])) == 15 and max(map(int, scan4["Llama318B"]["R1_by_layer"])) == 31), 0)
check("Llama final R_1 > 0.5", 1, float(min(l1[0], l8[0]) > 0.5), 0)
check("Llama baseline output min % (1.5)", 1.5, pct(l8[1]), 0.05); check("Llama baseline output max % (24)", 24, pct(l1[1]), 0.5)
check("Llama-3.2-1B ablated output x peak (3.82)", 3.82, l1[0] * l1[1], 0.005)
check("Llama-3.1-8B ablated output x peak (7.04)", 7.04, l8[0] * l8[1], 0.005)
check("only Mistral, Qwen3 and the Llamas have late R_1 >= 0.5 (Gemma-2 none)", 1, float(all(
    v < 0.5 for k, v in J("rebuttal_bos_gemma2_2B_v001.json")["R1_by_layer"].items() if int(k) > M["gemma2_2B"]["j"] + 1)), 0)
gn = {int(k): v for k, v in J("stage6_regen_gemma2_2B_v001.json")["baseline_sink_rms"].items()}
check("Gemma-2 no BOS forms in its last block (h_25 < half peak, h_26 = peak)", 1, float(gn[25] < 0.5 * max(gn.values()) and gn[26] == max(gn.values())), 0)
check("LN rebuild R_f >= 0.5 (9 of 10)", 9, sum(M[t]["R_form"] >= 0.5 for t in LN10), 0)
# --- Introduction + abstract round (2026-12-14) -------------------------------------------------------------
# abstract: "one of the two blocks after the sink forms rewrites an ablated sink along its original direction and writes
# back more as partial removal increases" -> the block with the largest full-ablation write-back (ledger l_best0)
def sel_block_ok(t):
    pa = J(f"rebuttal_partial_ablation_{t}_v001.json")["summary"]; l = M[t]["l_best0"]
    ks = [pa[f"l={l}|dose={d}"]["kappa"]["mean"] for d in ("0.75", "0.5", "0.25", "0.1")]
    return all(x < y for x, y in zip(ks, ks[1:])) and pa[f"l={l}|dose=0.0"]["cos_O"]["mean"] >= 0.865
check("LN10: selected block aligned (cos >= 0.87) and write-back rising over partial doses", 10, sum(sel_block_ok(t) for t in LN10), 0)
check("RMS rebuild little of a fully ablated sink (max R_f 0.027 < LN min 0.37)", 1, float(max(M[t]["R_form"] for t in RMS5) < min(M[t]["R_form"] for t in LN10)), 0)
check("single-block onset in every sink-carrying model except Gemma-2 (prejump < 0.5)", 14, sum(M[t]["prejump"] < 0.5 for t in LN10 + RMS5 if t != "gemma2_2B"), 0)
check("attention to the first token recovers in RMSNorm models (Gemma-2 0.95, Llama-3.2-1B 0.54)", 1, float(round(M["gemma2_2B"]["attn_next0"], 2) == 0.95 and round(M["Llama321B"]["attn_next0"], 2) == 0.54), 0)
# --- Section 4 round (2026-12-14, v191) -----------------------------------------------------------------------
# Pinning, raw cluster count on the first 64 content tokens of prose (run_stage4_pathB.NFIX, depth_read.py, prose)
DR = {t: J(f"stage4_depthread_{t}_v001.json") for t in ("gpt2medium", "pythia14b", "Llama321B", "Llama318B", "Qwen38B")}
def dk(t): return {int(k): v["dK"] for k, v in DR[t]["dK_by_layer"].items()}
def sig(t): L = dk(t); return sum(v["hi"] < 0 for v in L.values()), sum(v["lo"] > 0 for v in L.values())
check("GPT-2 peak Delta K (-6.8)", -6.8, min(v["mean"] for v in dk("gpt2medium").values()), 0.05)
check("GPT-2 suppression over five blocks at dose 0; the others one block", 1, float(DR["gpt2medium"]["suppress"] == {"mode": "window", "origin": 4, "w": 5, "dose": 0.0} and all(DR[t]["suppress"]["mode"] == "single" for t in DR if t != "gpt2medium")), 0)
check("every depth read within the 10% perplexity bound", 1, float(all(DR[t]["in_guardrail"] and DR[t]["ppl_incr"] <= 0.10 for t in DR)), 0)
check("GPT-2 largest release (most negative peak)", 1, float(min(DR, key=lambda t: min(v["mean"] for v in dk(t).values())) == "gpt2medium"), 0)
check("Llama-3.2-1B weak release (negative layers, none positive)", 1, float(sig("Llama321B")[0] > 0 and sig("Llama321B")[1] == 0), 0)
check("Pythia and Llama-3.1-8B mixed (both signs significant)", 1, float(all(min(sig(t)) > 0 for t in ("pythia14b", "Llama318B"))), 0)
check("Qwen3 no release (no significantly negative layer)", 0, sig("Qwen38B")[0], 0)
fr = {t: J(f"stage4_dose_form_{t}_v001.json")["domains"]["prose"]["single_origin"]["rows"][-1] for t in ("pythia14b", "Llama321B", "Llama318B", "Qwen38B")}
check("full single-block removal rows are dose 0", 1, float(all(r["dose"] == 0.0 for r in fr.values())), 0)
check("full removal perplexity min % (893, Pythia)", 893, 100 * min(r["ppl_incr"] for r in fr.values()), 0.5)
check("full removal perplexity max % (1.8e7, Llama-3.1-8B)", 1.8, 100 * max(r["ppl_incr"] for r in fr.values()) / 1e7, 0.05)
def disp(t, a):
    d = J(f"stage4_attn_{t}_v001.json"); L = {int(k): v for k, v in d["doses"][a]["dK_by_layer"].items()}
    post = [l for l in L if l >= d["origin"]]; return d["doses"][a]["ppl_incr"] <= 0.10, sum(L[l]["lo"] > 0 for l in post) / len(post)
AT = [disp(t, a) for t in DR for a in ("0.8", "0.6", "0.4")]
check("attention intervention within the bound at alpha 0.4/0.6/0.8 (15 runs)", 15, sum(g for g, _ in AT), 0)
check("cluster count rises in most affected layers (min share 0.71, GPT-2 at 0.8)", 0.71, min(f for _, f in AT), 0.005)
# Clustering: projected net rise through 35 degrees; interaction energy net rise but non-monotone in every model
for tau in ("20", "25", "35"):     # 30 is checked above
    check(f"projected net rise at {tau} deg (4)", 4, 5 - G["proj_k4"][tau]["n_net_decrease"], 0)
RA = J("stage2_theory_reaudit_v001.json")["per_model"]
check("interaction energy net rise in all five (raw and projected)", 10, sum(RA[t][k][2] > 0 for t in RA for k in ("Ebeta_raw", "Ebeta_proj_k4")), 0)
def e_falls(t, view):
    E = J(f"stage2_depth_profiles_{t}_v001.json")["domains"]["prose"][view]["E_beta"]
    lo, hi = np.array(E["ci_lo"], float), np.array(E["ci_hi"], float)
    return any(lo[a] > hi[b] for a in range(len(lo)) for b in range(a + 1, len(lo)))
check("energy falls beyond bootstrap error between some layers, every model, raw and projected", 10, sum(e_falls(t, v) for t in RA for v in ("raw", "proj_k4")), 0)
# Kinetic: U-shape (iid fillers)
US = {t: J(f"stage5_ushape_{t}_v001.json")["by_filler"]["iid"] for t in RA}
check("interior minima fall (never rise) with context, all five", 5, sum(all(a["min_interior"] >= b["min_interior"] for a, b in zip(US[t], US[t][1:])) for t in US), 0)
check("Pythia U-shape at 1 of 4 contexts (less consistent)", 1, sum(r["is_ushape"] for r in US["pythia14b"]), 0)
check("other four show the U-shape at most contexts", 1, float(all(sum(r["is_ushape"] for r in US[t]) > len(US[t]) / 2 for t in US if t != "pythia14b")), 0)
qu = [r for r in US["Qwen38B"] if r["ctx_tokens"] == 602][0]
check("Qwen3-8B interior minimum 0.72 below the weaker end at 602 tokens", 0.72, min(qu["primacy"], qu["recency"]) - qu["min_interior"], 0.005)
# --- Final sweeps (2026-12-14, v193) ------------------------------------------------------------------------
check("denominator drop vs PR, eight models with a sink (rho 0.43)", 0.43, spearmanr([r["norm_anchor"] for r in tro if r["tag"] != "olmo2_7B"], [r["PR_dir"] for r in tro if r["tag"] != "olmo2_7B"])[0], 0.005)
check("denominator drop vs PR, eight models with a sink (p 0.29)", 0.29, spearmanr([r["norm_anchor"] for r in tro if r["tag"] != "olmo2_7B"], [r["PR_dir"] for r in tro if r["tag"] != "olmo2_7B"])[1], 0.005)
check("nine models include sink-free OLMo-2, exclude Gemma-2", 1, float(len(tro) == 9 and "olmo2_7B" in [r["tag"] for r in tro]), 0)
check("Section 4 full-removal operation is at the formation layer j", 1, float(all(J(f"stage4_dose_form_{t}_v001.json")["origin"] == M[t]["j"] for t in ("pythia14b", "Llama321B", "Llama318B", "Qwen38B"))), 0)
check("no full-ablation damage for OLMo-1 (Table 2 '--'), present for the other 13 sink models", 1, float(all("frag" not in M[t] for t in ("olmo1B", "olmo7B")) and sum("frag" in M[t] for t in SINK) == 13), 0)
print(f"\n{n - len(fails)}/{n} checks passed")
if fails:
    print("FAILED:", fails); sys.exit(1)
