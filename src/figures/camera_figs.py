"""The paper's figures and the per-model table, all read from results/camera_ledger_v001.json (plus the
per-layer profiles it points to and, when present, results/camera_sink_bridge_<tag>_v001.json).

  figures/construction.{pdf,png}  one-block restoration R1(l) and sink magnitude for GPT-2 and Llama-3.2-1B, with
                                   the constructor block, the formed-sink blocks and the width run marked
  figures/census.{pdf,png}        (a) formed-sink restoration ratio per model, (b) write-back vs removed fraction
  figures/fragility.{pdf,png}     formed-sink restoration vs perturbation damage (13 models)
  tables/models.tex               per-model table
Colorblind-safe (Wong): LayerNorm blue, RMSNorm orange.
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "..", "results")
FIG = os.path.join(HERE, "..", "..", "figures")
TAB = os.path.join(HERE, "..", "..", "tables")
LED = json.load(open(os.path.join(R, "camera_ledger_v001.json")))
M = LED["models"]
C = {"LN": "#0072B2", "RMS": "#E69F00"}
MK = {"seq-LN": "o", "par-LN": "s", "np-LN": "D", "pre-RMS": "^", "pre-RMS+QK": "v", "sandwich-RMS": "P"}
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6, "pdf.fonttype": 42, "ps.fonttype": 42})
DISPLAY = {"gpt2medium": "GPT-2-medium", "gptneo13B": "GPT-Neo-1.3B", "opt13B": "OPT-1.3B", "bloom17B": "BLOOM-1.7B",
           "gptj6B": "GPT-J-6B", "pythia14b": "Pythia-1.4B", "falcon7B": "Falcon-7B", "phi2": "Phi-2",
           "olmo1B": "OLMo-1-1B", "olmo7B": "OLMo-1-7B", "Llama321B": "Llama-3.2-1B", "Llama318B": "Llama-3.1-8B",
           "mistral7B": "Mistral-7B", "Qwen38B": "Qwen3-8B", "gemma2_2B": "Gemma-2-2B", "olmo2_7B": "OLMo-2-7B"}
ORDER = ["gpt2medium", "gptneo13B", "opt13B", "bloom17B", "gptj6B", "pythia14b", "falcon7B", "phi2", "olmo1B",
         "olmo7B", "Llama321B", "Llama318B", "mistral7B", "Qwen38B", "gemma2_2B"]


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, f"{name}.png"), dpi=220, bbox_inches="tight")


def label(t):
    r = M[t]
    return f"{r['name']}-{r['size']}" if r["name"] in ("OLMo-1", "Llama-3.2", "Llama-3.1") else r["name"]


def fig_construction():
    scan = json.load(open(os.path.join(R, "stage4_ignition_scan_v001.json")))
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 2.55), sharex=True)
    for ax, t, ttl in [(axes[0], "gpt2medium", "GPT-2 (LayerNorm)"), (axes[1], "Llama321B", "Llama-3.2-1B (RMSNorm)")]:
        s = scan[t]
        r1 = {int(k): v for k, v in s["R1_by_layer"].items()}
        base = {int(k): v for k, v in s["baseline_sink_rms"].items()}
        mx = max(base.values()); j = M[t]["j"]
        Ls = list(range(0, 10))
        cols = []
        for l in Ls:
            if l == j - 1: cols.append("0.25")                     # constructor block
            elif l in (j, j + 1): cols.append(C[M[t]["norm"]])      # formed-sink blocks
            else: cols.append("0.78")                              # before formation / later
        vals = [min(r1.get(l, np.nan), 1.6) for l in Ls]
        ax.bar(Ls, vals, color=cols, width=0.7, edgecolor="k", linewidth=0.3, zorder=2)
        for l, v in zip(Ls, vals):
            if v < 0.06:
                ax.text(l, 0.07, f"{r1[l]:.3f}" if r1[l] >= 0.001 else "<.001", ha="center", va="bottom",
                        fontsize=5.2, rotation=90, color="0.2")
        ax.plot(Ls, [base[l + 1] / mx for l in Ls], color="k", lw=1.0, marker=".", ms=3, zorder=3)
        ax.axhline(0.5, color="0.45", lw=0.7, ls=":", zorder=1)
        ax.axvline(j - 0.5, color="0.3", lw=0.7, ls="--", zorder=1)
        ax.set_ylim(0, 1.7); ax.set_yticks([0, 0.5, 1.0, 1.5])
        ax.text(0.01, 0.97, ttl, transform=ax.transAxes, va="top", fontsize=6.8)
        run = [l for l in Ls if r1.get(l, 0) >= 0.5]
        if run:   # contiguous run nearest formation (both models: a single run in this window)
            yb = 1.17
            ax.annotate("", xy=(min(run) - 0.4, yb), xytext=(max(run) + 0.4, yb),
                        arrowprops=dict(arrowstyle="|-|", lw=0.6, mutation_scale=2.5))
            ax.text(max(run) + 0.55, yb, f"width {len(run)}", ha="left", va="center", fontsize=5.8)
    axes[1].set_xlabel(r"block $\ell$ (reads $h_\ell$, writes $h_{\ell+1}$)")
    axes[1].set_xticks(range(0, 10))
    fig.text(0.0, 0.5, r"$R_1(\ell)$ (bars),  $m(\ell{+}1)/\max m$ (line)", rotation=90, va="center", fontsize=7)
    h = [plt.Rectangle((0, 0), 1, 1, fc="0.25", ec="k", lw=0.3, label=r"constructor ($j{-}1$)"),
         plt.Rectangle((0, 0), 1, 1, fc=C["LN"], ec="k", lw=0.3, label=r"formed sink, LN ($j, j{+}1$)"),
         plt.Rectangle((0, 0), 1, 1, fc=C["RMS"], ec="k", lw=0.3, label=r"formed sink, RMS ($j, j{+}1$)")]
    axes[1].legend(handles=h, loc="upper right", fontsize=5.4, framealpha=0.9, handlelength=1.0,
                   borderpad=0.3, labelspacing=0.25)
    fig.tight_layout(pad=0.2, h_pad=0.25); fig.subplots_adjust(left=0.135)
    save(fig, "construction")


def fig_census():
    # 3.465 in wide: the tight box is 260.3 x 149.2 pt, the aspect ratio the paper's column layout was set with
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.465, 1.9), gridspec_kw=dict(width_ratios=[1.0, 1.15]))
    rng = np.random.default_rng(1)
    xr = 1.6  # RMSNorm column; far enough from LayerNorm that the two tick labels do not touch
    for t in ORDER:
        r = M[t]; x = (0 if r["norm"] == "LN" else xr) + rng.uniform(-0.17, 0.17)
        olmo = t.startswith("olmo")
        a.scatter(x, r["R_form"], marker=MK[r["design"]], s=22, facecolor="white" if olmo else C[r["norm"]],
                  edgecolor=C[r["norm"]] if olmo else "k", linewidth=0.8 if olmo else 0.4, zorder=3)
        if t == "olmo7B":  # below the cluster with a leader, clear of the 0.5 line and the y tick labels
            a.annotate(label(t), (x, r["R_form"]), xytext=(-0.35, 0.105), textcoords="data", fontsize=5.2,
                       va="center", ha="center",
                       arrowprops=dict(arrowstyle="-", lw=0.4, color="0.35", shrinkA=0.5, shrinkB=3))
        elif t in ("gptj6B", "olmo1B", "gemma2_2B"):
            left = t == "gemma2_2B"  # Gemma-2 labeled on its left, inside the axes
            a.annotate(label(t), (x, r["R_form"]), xytext=(-4 if left else 4, 0), textcoords="offset points",
                       fontsize=5.2, va="center", ha="right" if left else "left")
    a.set_yscale("log"); a.set_ylim(3e-4, 8); a.set_xlim(-0.95, 2.0)
    a.axhline(0.5, color="0.45", lw=0.7, ls=":")
    a.set_xticks([0, xr]); a.set_xticklabels(["LayerNorm", "RMSNorm"])
    a.set_ylabel(r"formed-sink restoration $R_{\mathrm{f}}$")
    a.text(0.02, 0.98, "(a)", transform=a.transAxes, va="top", fontsize=7)
    removed = [0.25, 0.5, 0.75, 0.9, 1.0]; doses = ["0.75", "0.5", "0.25", "0.1", "0.0"]
    for t in ORDER:
        r = M[t]; olmo = t.startswith("olmo")
        y = [r["kappa_by_dose"][d] for d in doses]
        b.plot(removed, np.clip(y, -0.3, 1.75), color=C[r["norm"]], lw=0.9, ls="--" if olmo else "-",
               marker=MK[r["design"]], ms=2.4, mfc="white" if olmo else C[r["norm"]], mew=0.5, alpha=0.9)
    b.annotate("OLMo-1-1B (clipped)", (0.45, 1.81), fontsize=5.2, va="bottom")  # above the clipped line
    b.axhline(0, color="0.45", lw=0.6)
    b.set_ylim(-0.3, 2.0); b.set_xlim(0.2, 1.04); b.set_yticks([0, 0.5, 1.0, 1.5])
    b.set_xlabel("fraction of sink removed")
    b.set_ylabel(r"write-back $\kappa$")
    b.text(0.02, 0.98, "(b)", transform=b.transAxes, va="top", fontsize=7, zorder=5)
    h = [plt.Line2D([], [], color=C["LN"], marker="o", ms=3, lw=0.9, label="LayerNorm"),
         plt.Line2D([], [], color=C["LN"], marker="D", ms=3, mfc="white", ls="--", lw=0.9, label="OLMo-1 (LN)"),
         plt.Line2D([], [], color=C["RMS"], marker="^", ms=3, lw=0.9, label="RMSNorm")]
    a.legend(handles=h, loc="lower left", fontsize=5.3, framealpha=0.9, handlelength=1.6, borderpad=0.3)
    fig.tight_layout(pad=0.2, w_pad=0.6)
    save(fig, "census")


def fig_fragility():
    fr = LED["summary"]["correlations"]["census_vs_logfrag_all"]
    fig, ax = plt.subplots(figsize=(3.3, 1.95))
    for t in fr["models"]:
        r = M[t]; y = np.log10(1 + r["frag"])        # log10 of the perplexity ratio after zeroing the sink
        ax.scatter(r["R_form"], y, marker=MK[r["design"]], s=24, color=C[r["norm"]], edgecolor="k", lw=0.4, zorder=3)
        dx, dy, ha = {"gpt2medium": (4, 3, "left"), "Llama318B": (4, 0, "left"), "Qwen38B": (4, 0, "left"),
                      "pythia14b": (4, 2, "left"), "gptneo13B": (4, 0, "left"), "mistral7B": (4, 0, "left"),
                      "gemma2_2B": (4, -2, "left"), "Llama321B": (4, -4, "left")}.get(t, (None, None, None))
        if dx is not None:
            ax.annotate(label(t), (r["R_form"], y), xytext=(dx, dy), textcoords="offset points", fontsize=5.3,
                        ha=ha, va="center")
    ax.set_xscale("log"); ax.set_xlim(5e-4, 4)
    ax.set_xlabel(r"formed-sink restoration $R_{\mathrm{f}}$")
    ax.set_ylabel(r"damage, $\log_{10}$ perplexity ratio")
    ax.text(0.98, 0.97, rf"Spearman $\rho={fr['rho']:.2f}$, $n={fr['n']}$", transform=ax.transAxes, ha="right",
            va="top", fontsize=6.3)
    h = [plt.Line2D([], [], marker="o", ls="", color=C["LN"], mec="k", mew=0.4, label="LayerNorm"),
         plt.Line2D([], [], marker="^", ls="", color=C["RMS"], mec="k", mew=0.4, label="RMSNorm")]
    ax.legend(handles=h, loc="lower left", fontsize=5.6, framealpha=0.9)
    fig.tight_layout(pad=0.2)
    save(fig, "fragility")


def sig2(x):
    if x is None: return "--"
    if x >= 1000:
        e = int(np.floor(np.log10(x))); return rf"${x / 10 ** e:.1f}{{\times}}10^{{{e}}}$"
    return f"{x:.2g}" if x < 10 else f"{x:.0f}"


def neg(t):
    return t.replace("-", "$-$", 1) if t.startswith("-") else t


def fmt_r(x):
    return f"{x:.2f}" if x >= 0.1 else f"{x:.2g}"


def fmt_k(x):
    v = 100 * x
    return "0.0" if abs(v) < 0.05 else neg(f"{v:.1f}")


def fmt_ratio(x):
    if x < 10: return f"{x:.2f}"
    if x < 1000: return f"{x:.0f}"
    return sig2(x)


def table_models():
    rows = []
    for t in ORDER + ["olmo2_7B"]:
        r = M[t]
        bp = os.path.join(R, f"camera_sink_bridge_{t}_v001.json")
        if os.path.exists(bp):
            bj = json.load(open(bp)); br = f"{bj['attn_tok0_frac']:.2f} & {bj['mass_eq_attn_frac']:.2f}"
        else:
            br = r"-- & --"
        nm = DISPLAY[t]
        ck = r"$^\dagger$" if r["checkpoint"] != "base" else ""
        bos = r"$^\ast$" if r["bos"] else ""
        if r.get("sink") is False:
            rows.append(rf"{nm} & {r['year']} & {r['design']} & {r['pe']} & \multicolumn{{8}}{{c}}{{no massive-activation sink}} & {br} \\")
            continue
        dmg = fmt_ratio(r["frag"] + 1) if "frag" in r else "--"
        rows.append(
            rf"{nm}{ck}{bos} & {r['year']} & {r['design']} & {r['pe']} & {r['j']} & "
            rf"{fmt_r(r['R_form'])} & {fmt_k(r['kappa075'])} & {fmt_k(r['kappa0'])} & {neg(f"{r['cos0']:.2f}")} & "
            rf"{r['attn_next0']:.2f} & {r['width']}\,({r['n_pre']}) & {dmg} & {br} \\")
        if t in ("bloom17B", "phi2", "olmo7B"):
            rows.append(r"\midrule")
        if t == "gemma2_2B":
            rows.append(r"\midrule")
    body = "\n".join(rows)
    tex = rf"""\begin{{table*}}[t]\centering\small\setlength{{\tabcolsep}}{{4.2pt}}
% source: results/camera_ledger_v001.json (src/analysis/camera_ledger.py); bridge columns: results/camera_sink_bridge_*_v001.json
% generated by src/figures/camera_figs.py -- do not edit by hand
\begin{{tabular}}{{lcllrrrrrrcrcc}}
\toprule
 & & & & & \multicolumn{{5}}{{c}}{{formed sink ablated at $j$ or $j{{+}}1$}} & & & \multicolumn{{2}}{{c}}{{sink token}} \\
\cmidrule(lr){{6-10}}\cmidrule(lr){{13-14}}
Model & Year & Design & PE & $j$ & $R_{{\mathrm{{f}}}}$ & $\kappa_{{.75}}$\% & $\kappa_0$\% & cos & attn & width\,(pre) & damage & at 0 & agree \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{Per-model sink construction. Design: sequential (seq) or parallel-block (par) pre-LayerNorm, non-parametric
pre-LayerNorm (np), pre-RMSNorm with optional QK-norm, Gemma-2's sandwich RMSNorm (before and after each sublayer), and
OLMo-2's RMSNorm on sublayer outputs only. PE is the positional encoding (RoPE is rotary), and $j$ is the jump layer. $R_{{\mathrm{{f}}}}=\max(R_1(j),R_1(j{{+}}1))$ after
zeroing the outlier coordinates. $\kappa_{{.75}}$ and $\kappa_0$ give the share of the removed vector that the stronger
of blocks $j$, $j{{+}}1$ writes back when $25\%$ or all of it is removed. At full ablation, cos is the cosine between
the rewritten and baseline outlier vectors, and attn measures how much content tokens attend to position $0$ in the next
block, relative to baseline. Width is the restoration width, with the number of its blocks that precede the
constructor in parentheses. Damage is the perplexity ratio after zeroing the sink at formation (not measured for OLMo-1). The last two
columns give the fraction of prompts on which the attention-sink token is position $0$ and on which it carries the
largest activation. $^\dagger$Post-trained checkpoint, all others base. $^\ast$Run with the BOS token, all
others without inserted special tokens.}}
\label{{tab:models}}
\end{{table*}}
"""
    os.makedirs(TAB, exist_ok=True)
    open(os.path.join(TAB, "models.tex"), "w").write(tex)


if __name__ == "__main__":
    fig_construction(); fig_census(); fig_fragility(); table_models()
    print("wrote construction, census, fragility figures and tables/models.tex")
