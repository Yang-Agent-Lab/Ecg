"""论文图（期刊排版规范版）：图 2–6。
按 Elsevier 版面尺寸直接出图（单栏 90 mm、1.5 栏 140 mm、双栏 190 mm），Arial 7 pt，Okabe–Ito 色盲友好配色。
所有模型在各图中使用同一套颜色、线型和标记。

用法：python journal_figs.py --res results --res_gpu results_bspc_gpu/results --out figures_journal
"""
import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

MM = 1 / 25.4
LEADS = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
CLASSES = ["1AVB", "AF", "CD", "HYP", "LBBB", "MI", "NORM", "PAC", "PVC", "RBBB", "STTC"]
SOURCES = ["PTB-XL", "Chapman-Ningbo", "Georgia", "CPSC"]
INK, INK2, GRAY = "#1a1a1a", "#4d4d4d", "#9a9a9a"

# 模型样式：本文方法用醒目的朱红/橙，基线用蓝绿灰
MODELS = {
    "riemann_wb": dict(label="Riemann, whole + bands (proposed)", color="#D55E00", ls="-", marker="o", lw=1.4, z=6),
    "riemann_w": dict(label="Riemann, whole only", color="#E69F00", ls="-", marker="s", lw=1.0, z=5),
    "fuse": dict(label="ResNet + Riemann fusion", color="#CC79A7", ls="--", marker="D", lw=1.0, z=4),
    "minirocket": dict(label="MiniRocket", color="#009E73", ls="--", marker="^", lw=1.0, z=3),
    "cnn": dict(label="ResNet (ERM)", color="#0072B2", ls=":", marker="v", lw=1.0, z=3),
    "coral": dict(label="ResNet + Deep CORAL", color="#56B4E9", ls=":", marker="<", lw=1.0, z=3),
    "cnn_aug": dict(label="ResNet + noise augmentation", color="#000000", ls="-.", marker="x", lw=1.0, z=4),
}
VARIANTS = {
    "none": dict(label="No alignment", color=GRAY, ls="--", marker="s"),
    "train_rc": dict(label="Train-source re-centering (strict DG)", color="#D55E00", ls="-", marker="o"),
    "test_rc": dict(label="+ Test-source re-centering", color="#0072B2", ls=":", marker="^"),
}
DIVERGING = LinearSegmentedColormap.from_list(
    "div", ["#053061", "#2166ac", "#92c5de", "#f7f7f7", "#f4a582", "#b2182b", "#67001f"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"])


def setup():
    for f in ["/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
        if Path(f).exists():
            font_manager.fontManager.addfont(f)
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "axes.titleweight": "normal",
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
        "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "lines.linewidth": 1.0, "lines.markersize": 3, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "legend.frameon": False, "legend.handlelength": 2.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def panel(ax, s, x=-0.16, y=1.04):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def ygrid(ax):
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.4)
    ax.set_axisbelow(True)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    fig.savefig(out / f"{name}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def text_color(rgba):
    r, g, b = rgba[:3]
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else INK


# ---------------------------------------------------------------- 图 2：域偏移
def fig2(res, out):
    D = pd.read_csv(res / "e3_source_mean_distance.csv", index_col=0).loc[SOURCES, SOURCES].values
    cc = pd.read_csv(res / "e3_class_cross_source_distance.csv").sort_values("reduction_%")
    fig = plt.figure(figsize=(190 * MM, 62 * MM), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.55])
    ax = fig.add_subplot(gs[0])
    Dm = np.ma.masked_where(np.eye(len(SOURCES), dtype=bool), D)
    im = ax.imshow(Dm, cmap=SEQ, vmin=0, vmax=np.ceil(D.max() * 4) / 4)
    short = ["PTB-XL", "Chapman-\nNingbo", "Georgia", "CPSC"]
    ax.set_xticks(range(4), short)
    ax.set_yticks(range(4), short)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(4):
        for j in range(4):
            if i != j:
                ax.text(j, i, f"{D[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color=text_color(im.cmap(im.norm(D[i, j]))))
            else:
                ax.text(j, i, "–", ha="center", va="center", color=GRAY, fontsize=6.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Riemannian distance between source means", fontsize=6.5)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(width=0.5, length=2)
    panel(ax, "a", x=-0.32)

    ax = fig.add_subplot(gs[1])
    y = np.arange(len(cc))
    ax.hlines(y, cc.after, cc.before, color="#bdbdbd", lw=1.6, zorder=1)
    ax.scatter(cc.before, y, s=14, color=GRAY, zorder=2, label="Before re-centering")
    ax.scatter(cc.after, y, s=14, color="#D55E00", zorder=3, label="After train-source re-centering")
    for yi, (b, r) in enumerate(zip(cc.before, cc["reduction_%"])):
        ax.text(b + 0.04, yi, f"−{r:.0f}%", va="center", fontsize=6, color=INK2)
    ax.set_yticks(y, cc.cls)
    ax.set_xlim(0, 2.35)
    ax.set_xlabel("Mean cross-source distance between class-conditional means")
    ax.xaxis.grid(True, color="#e6e6e6", lw=0.4)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.3)
    panel(ax, "b", x=-0.1)
    save(fig, out, "fig2_domain_shift")


# ---------------------------------------------------------------- 图 3：对齐方案与噪声
def fig3(res, out):
    df = pd.read_csv(res / "e4_noise_whole.csv")
    fig, axes = plt.subplots(1, 4, figsize=(190 * MM, 50 * MM), constrained_layout=True)
    for k, (ax, ts) in enumerate(zip(axes, SOURCES)):
        for v, st in VARIANTS.items():
            d = df[(df.test_source == ts) & (df.variant == v)].sort_values("sigma_mV")
            ax.plot(d.sigma_mV, d.macro_auroc, color=st["color"], ls=st["ls"], marker=st["marker"],
                    ms=3, mfc="white" if v == "none" else st["color"], label=st["label"])
        lo, hi = df[df.test_source == ts].macro_auroc.agg(["min", "max"])
        ax.set_ylim(np.floor(lo * 50) / 50 - 0.005, np.ceil(hi * 50) / 50 + 0.005)
        ax.set_xticks([0, 0.1, 0.2, 0.3])
        ax.set_xlabel("Gaussian noise σ (mV)")
        ax.set_title(ts, pad=3)
        ygrid(ax)
        panel(ax, "abcd"[k], x=-0.28)
    axes[0].set_ylabel("Macro-AUROC")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3)
    save(fig, out, "fig3_noise_alignment")


# ---------------------------------------------------------------- 图 4：导联对重要性
def fig4(res, out, top):
    mats = np.load(res / "importance_leadpair_train_rc.npy")
    vmax = np.ceil(np.abs(mats).max() * 10) / 10
    fig, axes = plt.subplots(3, 4, figsize=(190 * MM, 148 * MM), constrained_layout=True)
    axes = axes.ravel()
    mask = np.triu(np.ones((8, 8), dtype=bool), k=1)
    for c, ax in enumerate(axes[:11]):
        m = np.ma.masked_where(mask, mats[c])
        im = ax.imshow(m, cmap=DIVERGING, vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(8), LEADS)
        ax.set_yticks(range(8), LEADS)
        ax.tick_params(length=0, labelsize=6)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(CLASSES[c], pad=2, fontweight="bold")
        # 标出 |系数| 最大的导联/导联对
        t = top[top.cls == CLASSES[c]].iloc[0].pair.split("–")
        i, j = LEADS.index(t[-1]), LEADS.index(t[0])
        i, j = max(i, j), min(i, j)
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=0.9))
    ax = axes[11]
    ax.axis("off")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.5, aspect=12, location="bottom",
                      shrink=0.9)
    cb.set_label("Standardized LR coefficient\n(tangent-space, train-source re-centering)", fontsize=6.5)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(width=0.5, length=2)
    ax.text(0.5, 0.78, "Diagonal: lead variance\nOff-diagonal: lead-pair covariance\n"
                       "Box: largest |coefficient|",
            transform=ax.transAxes, ha="center", va="center", fontsize=6.5, color=INK2, linespacing=1.5)
    save(fig, out, "fig4_leadpair_importance")


# ---------------------------------------------------------------- 图 5：分波段重要性
def fig5(res, out):
    sh = pd.read_csv(res / "importance_band_share.csv", index_col=0, encoding="utf-8-sig")
    sh.columns = ["P wave", "QRS", "ST-T"]
    dom = sh.values.argmax(axis=1)
    order = sorted(range(len(sh)), key=lambda i: (dom[i], -sh.values[i, dom[i]]))
    sh = sh.iloc[order]
    fig, ax = plt.subplots(figsize=(90 * MM, 88 * MM), constrained_layout=True)
    im = ax.imshow(sh.values, cmap=SEQ, vmin=0, vmax=0.6, aspect="auto")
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
                    color=text_color(im.cmap(im.norm(v))), fontweight="bold" if j == sh.values[i].argmax() else None)
    ax.set_xticks(np.arange(-0.5, 3), minor=True)
    ax.set_yticks(np.arange(-0.5, len(sh)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03)
    cb.set_label("Share of |coefficient| per class")
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(width=0.5, length=2)
    save(fig, out, "fig5_band_importance")


# ---------------------------------------------------------------- 图 6：统一噪声协议
def fig6(res_gpu, out):
    d = pd.concat([pd.read_csv(res_gpu / "noise_curves.csv"), pd.read_csv(res_gpu / "noise_curves_minirocket.csv")])
    g = (d.groupby(["model", "kind", "level", "seed"]).macro_auroc.mean()
          .groupby(["model", "kind", "level"]).agg(["mean", "std"]))
    fig, axes = plt.subplots(1, 2, figsize=(190 * MM, 72 * MM), constrained_layout=True, sharey=True)
    for k, (ax, kind, xl) in enumerate(zip(axes, ["gaussian", "baseline"],
                                         ["Gaussian white noise σ (mV)", "Baseline wander amplitude (mV)"])):
        for m in ["cnn", "coral", "minirocket", "cnn_aug", "fuse", "riemann_w", "riemann_wb"]:
            st = MODELS[m]
            s = g.loc[(m, kind)]
            ax.errorbar(s.index, s["mean"], yerr=s["std"], color=st["color"], ls=st["ls"], marker=st["marker"],
                        lw=st["lw"], ms=3.2, capsize=1.5, elinewidth=0.6, capthick=0.6, zorder=st["z"],
                        mfc="white" if m in ("cnn", "coral") else st["color"], label=st["label"])
        ax.set_xlabel(xl)
        ax.set_xticks(sorted(d[d.kind == kind].level.unique()))
        ax.set_ylim(0.54, 0.92)
        ygrid(ax)
        panel(ax, "ab"[k], x=-0.12 if k == 0 else -0.05)
    axes[0].set_ylabel("Macro-AUROC")
    h, l = axes[0].get_legend_handles_labels()
    order = [6, 5, 4, 2, 0, 1, 3]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="outside lower center", ncol=4)
    save(fig, out, "fig6_noise_unified")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(Path(__file__).resolve().parent.parent / "models/outputs"))
    ap.add_argument("--res_gpu", default=str(Path(__file__).resolve().parent.parent / "models/outputs"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "reports/figures/journal"))
    a = ap.parse_args()
    res, res_gpu, out = Path(a.res), Path(a.res_gpu), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    setup()
    top = pd.read_csv(res / "importance_top_pairs_train_rc.csv", encoding="utf-8-sig")
    fig2(res, out)
    fig3(res, out)
    fig4(res, out, top)
    fig5(res, out)
    fig6(res_gpu, out)
    print("已保存到", out)


if __name__ == "__main__":
    main()
