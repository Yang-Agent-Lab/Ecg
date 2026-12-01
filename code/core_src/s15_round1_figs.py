"""第一轮修订的论文图：图 4（导联重要性 + ROAR 忠实性）、图 5（原始空间波段占比）。
用法：python s15_round1_figs.py --res results/interpret_v2 --out figures_journal"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import journal_figs as J
import matplotlib.pyplot as plt


def fig4(res, out):
    share = pd.read_csv(res / "summary_raw_lead_share.csv", index_col=0, encoding="utf-8-sig")
    st = pd.read_csv(res / "summary_stability.csv", encoding="utf-8-sig").set_index("cls")
    roar = pd.read_csv(res / "summary_roar_all.csv")
    order = share.max(axis=1).sort_values(ascending=False).index
    share = share.loc[order]
    fig = plt.figure(figsize=(190 * J.MM, 78 * J.MM), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1])
    ax = fig.add_subplot(gs[0])
    im = ax.imshow(share.values, cmap=J.SEQ, vmin=0, vmax=0.4, aspect="auto")
    ax.set_xticks(range(8), share.columns)
    ax.set_yticks(range(len(share)), [f"{c}  (ρ={st.loc[c, 'stability_spearman_mean']:.2f})" for c in share.index])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(share.shape[0]):
        jm = share.values[i].argmax()
        for j in range(8):
            v = share.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.8,
                    color=J.text_color(im.cmap(im.norm(v))), fontweight="bold" if j == jm else None)
    ax.set_xticks(np.arange(-0.5, 8), minor=True)
    ax.set_yticks(np.arange(-0.5, len(share)), minor=True)
    ax.grid(which="minor", color="white", lw=1.0)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Share of |attribution| (uniform = 0.125)", fontsize=6.5)
    cb.outline.set_linewidth(0.5)
    J.panel(ax, "a", x=-0.3, y=1.06)

    ax = fig.add_subplot(gs[1])
    per = roar.groupby(["test_source", "seed", "cls", "k", "kind"]).drop.mean().reset_index()
    g = per.groupby(["test_source", "seed", "k", "kind"]).drop.mean().groupby(["k", "kind"]).agg(["mean", "std"])
    styles = {"top": ("Most important leads", "#D55E00", "-", "o"),
              "random": ("Random leads", J.GRAY, "--", "s"),
              "bottom": ("Least important leads", "#0072B2", ":", "^")}
    for kind, (lab, col, ls, mk) in styles.items():
        s = g.xs(kind, level="kind")
        ax.errorbar([0] + list(s.index), [0] + list(s["mean"]), yerr=[0] + list(s["std"]), color=col, ls=ls,
                    marker=mk, ms=3.2, capsize=1.5, elinewidth=0.6, label=lab)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("Leads removed before retraining (ROAR)")
    ax.set_ylabel("Drop in per-class AUROC")
    J.ygrid(ax)
    ax.legend(loc="upper left")
    J.panel(ax, "b", x=-0.2, y=1.06)
    J.save(fig, out, "fig4_lead_importance_roar")


def fig5(res, out):
    sh = pd.read_csv(res / "summary_raw_band_share.csv", index_col=0, encoding="utf-8-sig")
    sh.columns = ["P wave", "QRS", "ST-T"]
    sh = sh.sort_values("QRS", ascending=False)
    fig, ax = plt.subplots(figsize=(90 * J.MM, 88 * J.MM), constrained_layout=True)
    im = ax.imshow(sh.values, cmap=J.SEQ, vmin=0, vmax=0.8, aspect="auto")
    ax.set_xticks(range(3), sh.columns)
    ax.set_yticks(range(len(sh)), sh.index)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(sh.shape[0]):
        for j in range(3):
            v = sh.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color=J.text_color(im.cmap(im.norm(v))), fontweight="bold" if j == sh.values[i].argmax() else None)
    ax.set_xticks(np.arange(-0.5, 3), minor=True)
    ax.set_yticks(np.arange(-0.5, len(sh)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03)
    cb.set_label("Share of |attribution| across bands")
    cb.outline.set_linewidth(0.5)
    J.save(fig, out, "fig5_band_share_raw")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(Path(__file__).resolve().parent.parent / "models/outputs/interpret_v2"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "reports/figures/journal"))
    a = ap.parse_args()
    J.setup()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    fig4(Path(a.res), Path(a.out))
    fig5(Path(a.res), Path(a.out))
