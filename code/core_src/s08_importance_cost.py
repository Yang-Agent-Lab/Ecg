"""BSPC 补充实验：主方法（train_rc）下的导联对重要性、分波段重要性，以及计算成本。

输出：
  results/importance_leadpair_train_rc.npy   (11, 8, 8)  整段特征集的导联对系数（4 折 × 3 种子平均）
  results/importance_top_pairs_train_rc.csv  每类 |系数| 前 5 的导联/导联对
  results/importance_band_share.csv          分波段特征集中 P / QRS / ST-T 三个波段的 |系数| 占比
  results/cost.csv                           计算成本（特征提取、训练、推理、参数量）
  figures/e5_leadpair_train_rc.png/.pdf
  figures/e5_band_share.png/.pdf

用法：python s08_importance_cost.py --workers 8
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import riemann as R
from features import record_covs
from pipeline import drop_degenerate, run_fold, tangent_features
from plotstyle import DIV_BLUE_RED, INK2, SEQ_BLUE, plt, setup

BANDS = ["P", "QRS", "STT"]
BAND_LABEL = {"P": "P wave", "QRS": "QRS", "STT": "ST-T"}


def coef_job(args):
    proc, ts, seed = args
    meta = pd.read_csv(f"{proc}/meta.csv")
    covs = np.load(f"{proc}/covs.npy")
    meta = drop_degenerate(meta, covs, verbose=False)
    Y, M = np.load(f"{proc}/Y.npy"), np.load(f"{proc}/M.npy")
    t0 = time.time()
    _, ex = run_fold(covs, Y, M, meta, ts, seed, "train_rc", ["whole", "bands"])
    return ts, seed, ex["models"]["whole"].coefs(), ex["models"]["bands"].coefs(), time.time() - t0


def plot_leadpair(mats, valid_c, path):
    n = len(C.INDEP_LEADS)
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
    fig.suptitle("Lead-pair importance in tangent space (train_rc, whole-record covariance, mean over 4 folds × 3 seeds)")
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot_band_share(share, path):
    fig, ax = plt.subplots(figsize=(4.6, 5.2))
    vmax = max(0.6, share.values.max())
    im = ax.imshow(share.values, cmap=SEQ_BLUE, vmin=0, vmax=vmax)
    ax.set_xticks(range(len(BANDS)), [BAND_LABEL[b] for b in BANDS])
    ax.set_yticks(range(len(share)), share.index)
    ax.grid(False)
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v / vmax > 0.5 else INK2)
    fig.colorbar(im, ax=ax, fraction=0.05, label="Share of |coefficient|")
    ax.set_title("Which waveform band each class relies on")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default=str(C.PROC_DIR))
    ap.add_argument("--out", default=str(C.RESULT_DIR))
    ap.add_argument("--fig", default=str(C.FIG_DIR))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n_timing", type=int, default=500)
    args = ap.parse_args()
    out, fig = Path(args.out), Path(args.fig)
    out.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    setup()

    meta = pd.read_csv(f"{args.proc}/meta.csv")
    sources = [s for s in C.SOURCE_NAMES if (meta.source == s).any()]
    jobs = [(args.proc, ts, seed) for ts in sources for seed in C.SEEDS]
    with Pool(args.workers) as pool:
        res = pool.map(coef_job, jobs)

    n = len(C.INDEP_IDX)
    d = n * (n + 1) // 2
    Ww = np.nanmean(np.stack([r[2] for r in res]), axis=0)          # (11, 36)
    Wb = np.nanmean(np.stack([r[3] for r in res]), axis=0)          # (11, 108)
    valid_c = [c for c in range(C.N_CLASSES) if np.isfinite(Ww[c]).all()]

    # 1) 导联对重要性（整段）
    mats = R.vec_to_sym(np.nan_to_num(Ww), n)
    np.save(out / "importance_leadpair_train_rc.npy", mats)
    plot_leadpair(mats, valid_c, fig / "e5_leadpair_train_rc")
    iu = np.triu_indices(n)
    rows = []
    for c in valid_c:
        v = mats[c][iu]
        for j in np.argsort(-np.abs(v))[:5]:
            a, b = C.INDEP_LEADS[iu[0][j]], C.INDEP_LEADS[iu[1][j]]
            rows.append(dict(cls=C.CLASSES[c], pair=a if a == b else f"{a}–{b}", coef=round(float(v[j]), 4)))
    pd.DataFrame(rows).to_csv(out / "importance_top_pairs_train_rc.csv", index=False, encoding="utf-8-sig")

    # 2) 分波段重要性：分波段特征集 108 维 = P(36) + QRS(36) + STT(36)
    absW = np.abs(np.nan_to_num(Wb)).reshape(C.N_CLASSES, len(BANDS), d).sum(axis=2)
    share = absW / np.maximum(absW.sum(axis=1, keepdims=True), 1e-12)
    share = pd.DataFrame(share, index=C.CLASSES, columns=BANDS).iloc[valid_c]
    share.round(4).to_csv(out / "importance_band_share.csv", encoding="utf-8-sig")
    plot_band_share(share, fig / "e5_band_share")
    print("分波段 |系数| 占比：\n" + share.round(3).to_string())

    # 3) 计算成本
    X = np.load(f"{args.proc}/X.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(meta), min(args.n_timing, len(meta)), replace=False))
    t0 = time.perf_counter()
    for i in idx:
        record_covs(np.asarray(X[i]), int(meta.valid_len.values[i]))
    t_cov = (time.perf_counter() - t0) / len(idx) * 1e3

    covs = np.load(f"{args.proc}/covs.npy")
    meta2 = drop_degenerate(meta, covs, verbose=False)
    Y, M = np.load(f"{args.proc}/Y.npy"), np.load(f"{args.proc}/M.npy")
    t0 = time.perf_counter()
    _, ex = run_fold(covs, Y, M, meta2, "Georgia" if "Georgia" in sources else sources[0], 42,
                     "train_rc", ["whole+bands"])
    t_fit = time.perf_counter() - t0
    clf, al, refs = ex["models"]["whole+bands"], ex["aligner"], ex["refs"]
    sub = covs[idx]
    t0 = time.perf_counter()
    clf.predict_proba(tangent_features(al.transform_test(sub), refs, "whole+bands"))
    t_inf = (time.perf_counter() - t0) / len(idx) * 1e3
    n_params = sum(m.coef_.size + m.intercept_.size for m in clf.models if m is not None)
    n_params += 2 * clf.scaler.n_features_in_                       # 标准化均值与方差
    n_params += 4 * n * (n + 1) // 2                                # 4 个参考点（对称矩阵）
    cost = pd.DataFrame([
        dict(item="特征提取（每条记录，单核）", value=round(t_cov, 2), unit="ms"),
        dict(item="训练一折（含对齐、11 个分类器、验证集调参）", value=round(t_fit, 1), unit="s"),
        dict(item="推理（每条记录，含对齐与切空间映射，单核）", value=round(t_inf, 3), unit="ms"),
        dict(item="可学习参数总数", value=int(n_params), unit="个"),
        dict(item="特征维度", value=int(clf.scaler.n_features_in_), unit="维"),
        dict(item="单折平均训练时间（整段与分波段两个特征集，s08 并行任务平均）", value=round(np.mean([r[4] for r in res]), 1), unit="s"),
    ])
    cost.to_csv(out / "cost.csv", index=False, encoding="utf-8-sig")
    print("\n计算成本：\n" + cost.to_string(index=False))


if __name__ == "__main__":
    main()
