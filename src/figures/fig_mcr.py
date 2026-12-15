"""Figure: cluster count vs depth (Mix-Compress-Refine) on the five core models, prose domain.
Two panels: RAW (top) and outlier-projected (bottom, proj_k4). Shows (a) cluster count is NON-monotone,
with no reference curve (the theory proves only that interaction energy rises along its idealized flow,
not that a fixed-cutoff cluster count falls), and (b) the early dip is
largely an outlier-dimension artifact -- it disappears under projection, and the projected trajectory
trends toward MORE clusters (spreading) on most models.
Source: results/stage2_depth_profiles_*_v001.json; results/stage2_theory_reaudit_v001.json.
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})   # AAAI forbids Type 3 fonts

R = os.path.join(os.path.dirname(__file__), "..", "..", "results")
FIG = os.path.join(os.path.dirname(__file__), "..", "..", "figures")
MODELS = [("gpt2medium", "GPT-2", "#0072B2"), ("pythia14b", "Pythia-1.4B", "#E69F00"),
          ("Llama321B", "Llama-3.2-1B", "#009E73"), ("Llama318B", "Llama-3.1-8B", "#CC79A7"),
          ("Qwen38B", "Qwen3-8B", "#D55E00")]


def main():
    fig, (axL, axR) = plt.subplots(2, 1, figsize=(3.4, 3.5), sharex=True, sharey=True)
    for tag, name, col in MODELS:
        d = json.load(open(os.path.join(R, f"stage2_depth_profiles_{tag}_v001.json")))
        for ax, proj in [(axL, "raw"), (axR, "proj_k4")]:
            K = d["domains"]["prose"][proj]["K"]["mean"]
            x = np.linspace(0, 1, len(K))
            ax.plot(x, np.array(K) / K[0], color=col, lw=1.6, label=name)
    for ax in (axL, axR):
        ax.axhline(1.0, color="0.6", lw=0.6, ls=":")                    # layer-0 reference
        ax.tick_params(labelsize=7)
    axR.set_xlabel("normalized depth", fontsize=8)
    for ax in (axL, axR):
        ax.set_ylabel("cluster count (rel. layer 0)", fontsize=8)
    axL.set_title("raw", fontsize=7.5)
    axR.set_title("outlier coordinates projected out", fontsize=7.5)
    axL.annotate("early dip", (0.02, 0.36), fontsize=7, color="0.35", va="top")
    axR.annotate("spreads\n(more clusters)", (0.35, 1.10), fontsize=7, color="0.35", va="top")
    axR.legend(fontsize=5.8, loc="lower left", framealpha=0.9, handlelength=1.1, ncol=1)
    # the headline is in the LaTeX caption
    fig.tight_layout(pad=0.3, h_pad=1.4)
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "mcr.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "mcr.png"), dpi=200, bbox_inches="tight")
    print("saved mcr.{pdf,png}")


if __name__ == "__main__":
    main()
