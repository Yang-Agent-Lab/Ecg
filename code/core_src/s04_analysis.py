"""第 4 步：分析实验 E3（域偏移量化）、E4（噪声鲁棒性）、E5（导联对重要性）。

用法：
  python s04_analysis.py e3
  python s04_analysis.py e4 --variants none train_rc test_rc --featset whole --n_sub 1000
  python s04_analysis.py e5 --variant test_rc        # 需要先跑 s03 生成 coefs_whole.npz
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import riemann as R
from features import BAND_KEYS, covs_for_indices
from pipeline import drop_degenerate, evaluate, run_fold, tangent_features
from plotstyle import DIV_BLUE_RED, INK2, SEQ_BLUE, SERIES, plt, setup


def load(proc):
    meta = pd.read_csv(f"{proc}/meta.csv")
    covs = np.load(f"{proc}/covs.npy")
    meta = drop_degenerate(meta, covs)
    return meta, covs, np.load(f"{proc}/Y.npy"), np.load(f"{proc}/M.npy")


# ================================================================ E3
def e3(args):
    """(a) 各源整段协方差黎曼均值的两两距离；(b) 同类跨源距离在重中心化前后的变化。"""
    meta, covs, Y, M = load(args.proc)
    ok = meta.ok.values == 1
    src = meta.source.values
    W = covs[:, BAND_KEYS.index("whole")]
    names = [s for s in C.SOURCE_NAMES if ((src == s) & ok).any()]
    means = {s: R.mean_riemann(W[(src == s) & ok], max_n=C.MEAN_SUBSAMPLE) for s in names}

    # (a) 源均值距离矩阵
    D = np.array([[R.distance_riemann(means[a], means[b]) for b in names] for a in names])
    pd.DataFrame(D, index=names, columns=names).to_csv(Path(args.out) / "e3_source_mean_distance.csv")

    # (b) 同类、不同源之间类条件均值的平均距离：原始 vs 各源重中心化后
    Wrc = W.copy()
    for s in names:
        m = (src == s) & ok
        Wrc[m] = R.recenter(W[m], means[s])
    rows = []
    for c, cls in enumerate(C.CLASSES):
        srcs = [s for s in names
                if ((src == s) & ok & (M[:, c] == 1) & (Y[:, c] == 1)).sum() >= 10]
        if len(srcs) < 2:
            continue
        cm_raw, cm_rc = {}, {}
        for s in srcs:
            m = (src == s) & ok & (M[:, c] == 1) & (Y[:, c] == 1)
            cm_raw[s] = R.mean_riemann(W[m], max_n=2000)
            cm_rc[s] = R.mean_riemann(Wrc[m], max_n=2000)
        pairs = list(combinations(srcs, 2))
        rows.append(dict(cls=cls, n_sources=len(srcs),
                         before=np.mean([R.distance_riemann(cm_raw[a], cm_raw[b]) for a, b in pairs]),
                         after=np.mean([R.distance_riemann(cm_rc[a], cm_rc[b]) for a, b in pairs])))
    cc = pd.DataFrame(rows)
    cc["reduction_%"] = 100 * (1 - cc.after / cc.before)
    cc.to_csv(Path(args.out) / "e3_class_cross_source_distance.csv", index=False)
    print(cc.round(3).to_string(index=False))

    setup()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    im = ax.imshow(D, cmap=SEQ_BLUE, vmin=0)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{D[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if D[i, j] > 0.6 * D.max() else INK2)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Riemannian distance")
    ax.set_title("(a) Distance between source means")

    ax = axes[1]
    x = np.arange(len(cc))
    ax.bar(x - 0.2, cc.before, 0.38, color=SERIES[0], label="Before re-centering")
    ax.bar(x + 0.2, cc.after, 0.38, color=SERIES[1], label="After per-source re-centering")
    ax.set_xticks(x, cc.cls)
    ax.set_ylabel("Mean cross-source distance\nof class-conditional means")
    ax.set_title("(b) Same-class cross-source distance")
    ax.set_ylim(0, 1.22 * max(cc.before.max(), cc.after.max()))
    ax.legend(loc="upper left", ncol=2)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(Path(args.fig) / "e3_domain_shift.png")
    fig.savefig(Path(args.fig) / "e3_domain_shift.pdf")
    print(f"图已保存：{args.fig}/e3_domain_shift.png")


# ================================================================ E4
def e4(args):
    """在干净训练集上训练，对测试源加不同强度高斯噪声（mV），比较各对齐方案的 macro-AUROC。"""
    meta, covs, Y, M = load(args.proc)
    X = np.load(f"{args.proc}/X.npy", mmap_mode="r")
    valid = meta.valid_len.values
    rows = []
    for ts in C.SOURCE_NAMES:
        if (meta.source == ts).sum() == 0:
            continue
        for v in args.variants:
            _, ex = run_fold(covs, Y, M, meta, ts, args.seed, v, [args.featset])
            al, refs, clf = ex["aligner"], ex["refs"], ex["models"][args.featset]
            te = ex["split"][2]
            rng = np.random.default_rng(args.seed)
            sub = te if len(te) <= args.n_sub else np.sort(rng.choice(te, args.n_sub, replace=False))
            for sigma in C.NOISE_SIGMAS_MV:
                cn, _ = covs_for_indices(X, valid, sub, noise_sigma=sigma, seed=args.seed)
                F = tangent_features(al.transform_test(cn), refs, args.featset)
                r = evaluate(clf.predict_proba(F), Y[sub], M[sub], clf.thresholds)
                auc = np.mean([x["auroc"] for x in r]) if r else np.nan
                rows.append(dict(test_source=ts, variant=v, sigma_mV=sigma, macro_auroc=auc))
                print(f"[{ts:>14s}] {v:<16s} σ={sigma:.2f} mV  AUROC={auc:.4f}")
    df = pd.DataFrame(rows)
    base = df[df.sigma_mV == 0].set_index(["test_source", "variant"]).macro_auroc
    df["rel_drop_%"] = df.apply(lambda r: 100 * (r.macro_auroc / base[(r.test_source, r.variant)] - 1), axis=1)
    df.to_csv(Path(args.out) / f"e4_noise_{args.featset}.csv", index=False)

    setup()
    srcs = list(df.test_source.unique())
    fig, axes = plt.subplots(1, len(srcs), figsize=(3.2 * len(srcs), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, ts in zip(axes, srcs):
        for k, v in enumerate(args.variants):
            d = df[(df.test_source == ts) & (df.variant == v)]
            ax.plot(d.sigma_mV, d.macro_auroc, marker="o", color=SERIES[k], label=v)
        ax.set_title(ts)
        ax.set_xlabel("Gaussian noise σ (mV)")
    axes[0].set_ylabel("Macro-AUROC")
    axes[-1].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(Path(args.fig) / f"e4_noise_{args.featset}.png")
    fig.savefig(Path(args.fig) / f"e4_noise_{args.featset}.pdf")
    print(f"图已保存：{args.fig}/e4_noise_{args.featset}.png")


# ================================================================ E5
def e5(args):
    """把 'whole' 特征集的切空间系数映射回 8×8 导联对矩阵，按类别画热图（跨折、跨种子平均）。"""
    f = Path(args.out) / "coefs_whole.npz"
    if not f.exists():
        raise SystemExit("缺少 coefs_whole.npz，请先运行 s03_run_loso.py（含 whole 特征集）")
    z = np.load(f)
    keys = [k for k in z.files if k.split("|")[2] == args.variant]
    if not keys:
        raise SystemExit(f"coefs_whole.npz 中没有对齐方案 {args.variant} 的结果")
    W = np.stack([z[k] for k in keys])            # (n_runs, 11, 36)
    Wm = np.nanmean(W, axis=0)
    n = len(C.INDEP_IDX)
    mats = R.vec_to_sym(np.nan_to_num(Wm), n)     # (11, 8, 8)
    np.save(Path(args.out) / f"e5_leadpair_{args.variant}.npy", mats)

    setup()
    valid_c = [c for c in range(C.N_CLASSES) if np.isfinite(Wm[c]).all()]
    ncol = 4
    nrow = int(np.ceil(len(valid_c) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 3.3 * nrow),
                             gridspec_kw={"hspace": 0.6, "wspace": 0.35})
    axes = np.atleast_1d(axes).ravel()
    vmax = np.abs(mats[valid_c]).max()
    for ax, c in zip(axes, valid_c):
        im = ax.imshow(mats[c], cmap=DIV_BLUE_RED, vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(n), C.INDEP_LEADS, rotation=90, fontsize=7)
        ax.set_yticks(range(n), C.INDEP_LEADS, fontsize=7)
        ax.grid(False)
        ax.set_title(C.CLASSES[c])
    for ax in axes[len(valid_c):]:
        ax.axis("off")
    fig.colorbar(im, ax=axes.tolist(), fraction=0.02, label="Standardized LR coefficient")
    fig.suptitle(f"Lead-pair importance in tangent space ({args.variant}, mean over folds × seeds)")
    fig.savefig(Path(args.fig) / f"e5_leadpair_{args.variant}.png")
    fig.savefig(Path(args.fig) / f"e5_leadpair_{args.variant}.pdf")
    print(f"图已保存：{args.fig}/e5_leadpair_{args.variant}.png")

    # 每类 top-5 导联对（按 |系数|），便于与临床判读规律对照
    iu = np.triu_indices(n)
    rows = []
    for c in valid_c:
        v = mats[c][iu]
        for j in np.argsort(-np.abs(v))[:5]:
            a, b = C.INDEP_LEADS[iu[0][j]], C.INDEP_LEADS[iu[1][j]]
            rows.append(dict(cls=C.CLASSES[c], pair=a if a == b else f"{a}–{b}", coef=v[j]))
    top = pd.DataFrame(rows)
    top.to_csv(Path(args.out) / f"e5_top_pairs_{args.variant}.csv", index=False)
    print(top.groupby("cls").pair.apply(lambda s: ", ".join(s)).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["e3", "e4", "e5"])
    ap.add_argument("--proc", default=str(C.PROC_DIR))
    ap.add_argument("--out", default=str(C.RESULT_DIR))
    ap.add_argument("--fig", default=str(C.FIG_DIR))
    ap.add_argument("--variants", nargs="+", default=["none", "train_rc", "test_rc"])
    ap.add_argument("--variant", default="test_rc")
    ap.add_argument("--featset", default="whole")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_sub", type=int, default=1000)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    Path(args.fig).mkdir(parents=True, exist_ok=True)
    {"e3": e3, "e4": e4, "e5": e5}[args.exp](args)


if __name__ == "__main__":
    main()
