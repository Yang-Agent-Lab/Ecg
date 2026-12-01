"""统一噪声协议结果汇总与作图：读取 noise_curves.csv 与 noise_curves_minirocket.csv。
输出 results/noise_table.csv、figures/e6_noise_curves.png/.pdf"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from plotstyle import SERIES, INK2, plt, setup

res = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "models/outputs")
fig_dir = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "reports/figures"); fig_dir.mkdir(exist_ok=True, parents=True)
d = pd.concat([pd.read_csv(res / "noise_curves.csv"), pd.read_csv(res / "noise_curves_minirocket.csv")])
ORDER = ["riemann_w", "riemann_wb", "minirocket", "cnn", "cnn_aug", "coral", "fuse"]
LABEL = {"riemann_w": "Riemann (whole)", "riemann_wb": "Riemann (whole+bands)", "minirocket": "MiniRocket",
         "cnn": "ResNet1d", "cnn_aug": "ResNet1d + noise aug.", "coral": "Deep CORAL", "fuse": "Fusion"}
STYLE = {"riemann_w": "-", "riemann_wb": "-", "minirocket": "--", "cnn": ":", "cnn_aug": "-.", "coral": ":", "fuse": "--"}
# 每个 (模型, 种子) 先对 4 个测试源取平均，再对 3 个种子求均值和标准差
g = d.groupby(["model", "kind", "level", "seed"]).macro_auroc.mean().groupby(["model", "kind", "level"]).agg(["mean", "std"])
g.round(4).to_csv(res / "noise_table.csv")
setup()
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
for ax, kind, xl in zip(axes, ["gaussian", "baseline"], ["Gaussian noise σ (mV)", "Baseline wander amplitude (mV)"]):
    for i, m in enumerate(ORDER):
        s = g.loc[(m, kind)]
        ax.errorbar(s.index, s["mean"], yerr=s["std"], color=SERIES[i], ls=STYLE[m], marker="o", ms=3.5,
                    capsize=2, label=LABEL[m])
    ax.set_xlabel(xl); ax.set_title("Gaussian white noise" if kind == "gaussian" else "Baseline wander")
axes[0].set_ylabel("Macro-AUROC (mean of 4 LOSO folds)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
fig.savefig(fig_dir / "e6_noise_curves.png"); fig.savefig(fig_dir / "e6_noise_curves.pdf")
print(g.round(4).unstack(["kind", "level"])["mean"].to_string())
