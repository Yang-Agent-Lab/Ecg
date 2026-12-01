"""BSPC 补充实验：消融（均用 整段+分波段 特征，4 个测试源 × 3 个种子）。

  main          主方法：8 导联 + Ledoit–Wolf + 切空间 + train_rc（与 s03 对应配置相同）
  leads12       12 导联 + Ledoit–Wolf（收缩使秩亏矩阵变正定）
  sample_cov    8 导联 + 样本协方差（不收缩）
  euclid_flat   直接把协方差上三角拉平（欧氏，不取对数、不对齐）
  logeuclid     log(C) 上三角（Log-Euclidean，不对齐）
  ea            欧氏对齐（He & Wu：各源算术均值白化）后切空间
  mdm           train_rc 对齐后用最小黎曼距离分类器（每类阳性/阴性两个均值，四个矩阵距离求和）
  win_wide / win_narrow / win_early / win_late   波段窗口两侧各扩/缩 20 ms，或整体前移/后移 20 ms

用法：python s07_ablation.py --stage covs     # 计算消融所需的协方差（多进程）
      python s07_ablation.py --stage fit      # 拟合与评估（多进程）
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression  # noqa: F401  (MultiLabelLR 内部使用)

import config as C
import riemann as R
from features import BAND_KEYS, record_covs
from pipeline import Aligner, MultiLabelLR, drop_degenerate, evaluate, make_split, tangent_features

FEATSET = "whole+bands"


def shifted(windows, da, db):
    return {k: (a + da, b + db) for k, (a, b) in windows.items()}


W0 = C.BAND_WINDOWS
COV_VARIANTS = {
    "leads12": dict(leads=list(range(12))),
    "sample": dict(estimator="sample"),
    "win_wide": dict(windows=shifted(W0, -2, +2)),
    "win_narrow": dict(windows=shifted(W0, +2, -2)),
    "win_early": dict(windows=shifted(W0, -2, -2)),
    "win_late": dict(windows=shifted(W0, +2, +2)),
}
ABLATIONS = {   # name: (协方差文件, 方法)
    "main": ("main", "ts_train_rc"),
    "leads12": ("leads12", "ts_train_rc"),
    "sample_cov": ("sample", "ts_train_rc"),
    "euclid_flat": ("main", "euclid_flat"),
    "logeuclid": ("main", "logeuclid"),
    "ea": ("main", "ts_train_ea"),
    "mdm": ("main", "mdm_train_rc"),
    "win_wide": ("win_wide", "ts_train_rc"),
    "win_narrow": ("win_narrow", "ts_train_rc"),
    "win_early": ("win_early", "ts_train_rc"),
    "win_late": ("win_late", "ts_train_rc"),
}


def cov_path(proc, tag):
    return Path(proc) / ("covs.npy" if tag == "main" else f"covs_{tag}.npy")


# ================================================================ 阶段 1：协方差
_X = None


def _init_cov(path):
    global _X
    _X = np.load(path, mmap_mode="r")


def _cov_work(args):
    i, vl, kw = args
    r = record_covs(np.asarray(_X[i]), int(vl), **kw)
    return i, np.stack([r[k] for k in BAND_KEYS])


def stage_covs(proc, workers, only=None):
    meta = pd.read_csv(f"{proc}/meta.csv")
    for tag, kw in COV_VARIANTS.items():
        if only and tag not in only:
            continue
        out = cov_path(proc, tag)
        if out.exists():
            print(f"[跳过] {out.name} 已存在")
            continue
        t0 = time.time()
        L = len(kw.get("leads", C.INDEP_IDX))
        covs = np.zeros((len(meta), len(BAND_KEYS), L, L))
        jobs = [(i, vl, kw) for i, vl in enumerate(meta.valid_len.values)]
        with Pool(workers, initializer=_init_cov, initargs=(f"{proc}/X.npy",)) as pool:
            for i, c in pool.imap_unordered(_cov_work, jobs, chunksize=256):
                covs[i] = c
        np.save(out, covs)
        print(f"{out.name}：{covs.shape}，用时 {(time.time() - t0) / 60:.1f} 分钟", flush=True)


# ================================================================ 阶段 2：拟合
def euclid_align(covs_tr, src_tr, covs_list_other):
    """欧氏对齐：训练各源用算术均值白化；其他集合用训练合并算术均值白化。"""
    B = covs_tr.shape[1]
    out_tr = np.empty_like(covs_tr)
    for s in np.unique(src_tr):
        m = src_tr == s
        for b in range(B):
            out_tr[m, b] = R.recenter(covs_tr[m, b], covs_tr[m, b].mean(0))
    pool_mean = [covs_tr[:, b].mean(0) for b in range(B)]
    others = []
    for Cs in covs_list_other:
        o = np.empty_like(Cs)
        for b in range(B):
            o[:, b] = R.recenter(Cs[:, b], pool_mean[b])
        others.append(o)
    return out_tr, others


def flat_features(Cs, featset, log):
    keys = ["whole", "P", "QRS", "STT"] if featset == "whole+bands" else [featset]
    n = Cs.shape[-1]
    iu = np.triu_indices(n)
    feats = []
    for k in keys:
        M = Cs[:, BAND_KEYS.index(k)]
        M = R.logm(M) if log else M
        feats.append(M[:, iu[0], iu[1]])
    return np.concatenate(feats, axis=1)


def mdm_scores(Atr, Ytr, Mtr, Ate, seed, max_n=2000):
    """多标签 MDM：score_c = Σ_b [δ²(C, M_neg) − δ²(C, M_pos)]，越大越像阳性。"""
    rng = np.random.default_rng(seed)
    S = np.full((len(Ate), C.N_CLASSES), np.nan)
    for c in range(C.N_CLASSES):
        m = Mtr[:, c] == 1
        pos, neg = m & (Ytr[:, c] == 1), m & (Ytr[:, c] == 0)
        if pos.sum() < 2 or neg.sum() < 2:
            continue
        sc = np.zeros(len(Ate))
        for b in range(Atr.shape[1]):
            Mp = R.mean_riemann(Atr[pos, b], max_n=max_n, rng=rng)
            Mn = R.mean_riemann(Atr[neg, b], max_n=max_n, rng=rng)
            sc += R.distance_riemann(Mn, Ate[:, b]) ** 2 - R.distance_riemann(Mp, Ate[:, b]) ** 2
        S[:, c] = sc
    return S


def fit_one(job):
    name, proc, ts, seed = job
    cov_tag, method = ABLATIONS[name]
    covs = np.load(cov_path(proc, cov_tag), mmap_mode="r")
    meta = pd.read_csv(f"{proc}/meta.csv")
    meta = drop_degenerate(meta, np.load(cov_path(proc, "main"), mmap_mode="r"), verbose=False)
    Y, M = np.load(f"{proc}/Y.npy"), np.load(f"{proc}/M.npy")
    tr, va, te = make_split(meta, ts, seed)
    src = meta.source.values
    Ctr, Cva, Cte = (np.asarray(covs[i]) for i in (tr, va, te))
    t0 = time.time()

    if method in ("ts_train_rc", "mdm_train_rc"):
        al = Aligner("train_rc", seed=seed).fit(Ctr, src[tr])
        Atr, Ava, Ate = al.transform_train(Ctr, src[tr]), al.transform_train(Cva, src[va]), al.transform_test(Cte)
        refs = al.refs(Ctr.shape[-1])
        if method == "mdm_train_rc":
            S = mdm_scores(Atr, Y[tr], M[tr], Ate, seed)
            rows = evaluate(S, Y[te], M[te], np.zeros(C.N_CLASSES))
            return [dict(ablation=name, test_source=ts, seed=seed, fit_s=time.time() - t0, **r) for r in rows]
        Ftr, Fva, Fte = (tangent_features(A, refs, FEATSET) for A in (Atr, Ava, Ate))
    elif method == "ts_train_ea":
        Atr, (Ava, Ate) = euclid_align(Ctr, src[tr], [Cva, Cte])
        refs = [np.eye(Ctr.shape[-1])] * Ctr.shape[1]
        Ftr, Fva, Fte = (tangent_features(A, refs, FEATSET) for A in (Atr, Ava, Ate))
    elif method in ("euclid_flat", "logeuclid"):
        log = method == "logeuclid"
        Ftr, Fva, Fte = (flat_features(A, FEATSET, log) for A in (Ctr, Cva, Cte))
    else:
        raise ValueError(method)

    clf = MultiLabelLR().fit(Ftr, Y[tr], M[tr], Fva, Y[va], M[va])
    rows = evaluate(clf.predict_proba(Fte), Y[te], M[te], clf.thresholds)
    return [dict(ablation=name, test_source=ts, seed=seed, fit_s=time.time() - t0, **r) for r in rows]


def stage_fit(proc, out, workers, names, seeds):
    meta = pd.read_csv(f"{proc}/meta.csv")
    sources = [s for s in C.SOURCE_NAMES if (meta.source == s).any()]
    missing = {ABLATIONS[n][0] for n in names if not cov_path(proc, ABLATIONS[n][0]).exists()}
    if missing:
        raise SystemExit(f"缺少协方差文件 {missing}，请先运行 --stage covs")
    jobs = [(n, proc, ts, seed) for n in names for ts in sources for seed in seeds]
    rows, t0 = [], time.time()
    with Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(fit_one, jobs), 1):
            rows += r
            if r:
                print(f"  [{k}/{len(jobs)}] {r[0]['ablation']:<12s} {r[0]['test_source']:<15s} seed={r[0]['seed']} "
                      f"macro-AUROC {np.mean([x['auroc'] for x in r]):.4f}  ({(time.time() - t0) / 60:.1f} 分钟)",
                      flush=True)
    df = pd.DataFrame(rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "ablation_per_class.csv", index=False)

    macro = df.groupby(["ablation", "test_source", "seed"]).auroc.mean().reset_index()
    per_src = macro.groupby(["ablation", "test_source"]).auroc.agg(["mean", "std"]).unstack("test_source")
    mean4 = macro.groupby(["ablation", "seed"]).auroc.mean().groupby("ablation").agg(["mean", "std"])
    tab = pd.DataFrame(index=names)
    for s in sources:
        tab[s] = [f"{per_src.loc[n, ('mean', s)]:.4f} ± {per_src.loc[n, ('std', s)]:.4f}" for n in names]
    tab["四源平均"] = [f"{mean4.loc[n, 'mean']:.4f} ± {mean4.loc[n, 'std']:.4f}" for n in names]
    base = mean4.loc["main", "mean"] if "main" in mean4.index else np.nan
    tab["相对主方法"] = [f"{mean4.loc[n, 'mean'] - base:+.4f}" for n in names]
    tab.to_csv(out / "ablation_summary.csv", encoding="utf-8-sig")
    print("\n" + tab.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["covs", "fit"], required=True)
    ap.add_argument("--proc", default=str(C.PROC_DIR))
    ap.add_argument("--out", default=str(C.RESULT_DIR))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--names", nargs="+", default=list(ABLATIONS))
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    args = ap.parse_args()
    if args.stage == "covs":
        need = {ABLATIONS[n][0] for n in args.names} - {"main"}
        stage_covs(args.proc, args.workers, only=need)
    else:
        stage_fit(args.proc, args.out, args.workers, args.names, args.seeds)


if __name__ == "__main__":
    main()
