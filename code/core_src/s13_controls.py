"""第一轮修订 · 对照实验：分波段的收益是否真的来自“生理分窗”，以及 R 波定位质量。

1) 等维分窗对照（都与主方法同为 整段 + 3 个窗口 = 4 个 8×8 协方差 = 144 维，同样 train_rc + 切空间 + LR）
   uniform3       把有效段平均切成 3 段，每段一个协方差（不依赖 R 波，没有生理对齐）
   random_anchor  用与检测到的心拍数相同的随机时刻作锚点，套用与主方法相同的 P/QRS/ST-T 窗口
                  （窗口长度、拼接样本量都相同，只是锚点不在 R 波上）
   shuffled_rr    锚点 = 真实 R 波位置各自加上一个 [0.25, 0.75]×RR 的随机偏移（保留心律节奏，破坏波形对齐）
2) 简单特征基线（与主方法同为 144 维）
   simple         每个协方差取 8 个导联的对数方差 + 28 个 Pearson 相关系数，标准化后逐类 LR，不对齐
3) R 波定位质量
   rpeaks         每个数据源随机 500 条记录，与独立的参考检测器（NeuroKit2，II 导联）比较：
                  灵敏度、阳性预测值、F1（容差 ±50 ms）、定位误差中位数；并统计回退率

用法：python s13_controls.py --stage covs --workers 8
      python s13_controls.py --stage fit --workers 8
      python s13_controls.py --stage rpeaks --workers 8     # 需要 pip install neurokit2
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import riemann as R
from features import BAND_KEYS, band_samples, detect_r, highpass, lw_cov
from pipeline import Aligner, MultiLabelLR, drop_degenerate, evaluate, make_split, tangent_features

FEATSET = "whole+bands"
NL = len(C.INDEP_IDX)
COV_VARIANTS = ["uniform3", "random_anchor", "shuffled_rr"]
FIT_NAMES = ["main", "uniform3", "random_anchor", "shuffled_rr", "simple"]


def cov_path(proc, tag):
    return Path(proc) / ("covs.npy" if tag == "main" else f"covs_{tag}.npy")


# ================================================================ 1. 对照协方差
def control_covs(x12, valid_len, variant, rec_seed):
    xf = highpass(x12.astype(np.float64), valid_len)[C.INDEP_IDX]
    vl = max(valid_len, 16)
    whole = lw_cov(xf[:, :vl])
    out = [whole]
    if variant == "uniform3":
        edges = np.linspace(0, vl, 4).astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            out.append(lw_cov(xf[:, a:b]) if b - a >= 2 * NL else whole)
        return np.stack(out)
    r = detect_r(xf, valid_len) if valid_len > 30 else np.array([], int)
    rng = np.random.default_rng(rec_seed)
    if variant == "random_anchor":
        anchors = np.sort(rng.integers(0, max(valid_len, 1), size=len(r))) if len(r) else r
    elif variant == "shuffled_rr":
        if len(r) >= 2:
            rr = np.diff(r)
            rr = np.append(rr, np.median(rr))
            anchors = (r + rng.uniform(0.25, 0.75, size=len(r)) * rr).astype(int)
        else:
            anchors = r
    else:
        raise ValueError(variant)
    for name, win in C.BAND_WINDOWS.items():
        Z, nb = band_samples(xf, anchors, valid_len, win)
        out.append(whole if (Z is None or nb < 2 or Z.shape[1] < 2 * NL) else lw_cov(Z))
    return np.stack(out)


_X = None


def _init(path):
    global _X
    _X = np.load(path, mmap_mode="r")


def _cov_work(args):
    i, vl, variant = args
    return i, control_covs(np.asarray(_X[i]), int(vl), variant, rec_seed=100003 * i + 7)


def stage_covs(proc, workers):
    meta = pd.read_csv(f"{proc}/meta.csv")
    for v in COV_VARIANTS:
        out = cov_path(proc, v)
        if out.exists():
            print(f"[跳过] {out.name} 已存在")
            continue
        t0 = time.time()
        covs = np.zeros((len(meta), len(BAND_KEYS), NL, NL))
        jobs = [(i, vl, v) for i, vl in enumerate(meta.valid_len.values)]
        with Pool(workers, initializer=_init, initargs=(f"{proc}/X.npy",)) as pool:
            for i, c in pool.imap_unordered(_cov_work, jobs, chunksize=256):
                covs[i] = c
        np.save(out, covs)
        print(f"{out.name}：{covs.shape}，用时 {(time.time() - t0) / 60:.1f} 分钟", flush=True)


# ================================================================ 2. 拟合
def simple_features(Cs):
    """每个协方差：8 个对数方差 + 28 个 Pearson 相关系数。"""
    iu = np.triu_indices(NL, k=1)
    feats = []
    for b in range(Cs.shape[1]):
        S = Cs[:, b]
        d = np.sqrt(np.einsum("nii->ni", S))
        corr = S / (d[:, :, None] * d[:, None, :])
        feats += [np.log(d ** 2), corr[:, iu[0], iu[1]]]
    return np.concatenate(feats, axis=1)


def fit_job(job):
    name, proc, ts, seed = job
    tag = "main" if name == "simple" else name
    covs = np.load(cov_path(proc, tag), mmap_mode="r")
    meta = pd.read_csv(f"{proc}/meta.csv")
    meta = drop_degenerate(meta, np.load(cov_path(proc, "main"), mmap_mode="r"), verbose=False)
    Y, M = np.load(f"{proc}/Y.npy"), np.load(f"{proc}/M.npy")
    tr, va, te = make_split(meta, ts, seed)
    src = meta.source.values
    Ctr, Cva, Cte = (R.ensure_spd(np.asarray(covs[i])) for i in (tr, va, te))
    t0 = time.time()
    if name == "simple":
        Ftr, Fva, Fte = (simple_features(A) for A in (Ctr, Cva, Cte))
    else:
        al = Aligner("train_rc", seed=seed).fit(Ctr, src[tr])
        refs = al.refs(NL)
        Ftr, Fva, Fte = (tangent_features(A, refs, FEATSET) for A in (
            al.transform_train(Ctr, src[tr]), al.transform_train(Cva, src[va]), al.transform_test(Cte)))
    clf = MultiLabelLR().fit(Ftr, Y[tr], M[tr], Fva, Y[va], M[va])
    rows = evaluate(clf.predict_proba(Fte), Y[te], M[te], clf.thresholds)
    return [dict(control=name, test_source=ts, seed=seed, n_features=Ftr.shape[1], fit_s=time.time() - t0, **r)
            for r in rows]


def stage_fit(proc, out, workers, names, seeds):
    meta = pd.read_csv(f"{proc}/meta.csv")
    sources = [s for s in C.SOURCE_NAMES if (meta.source == s).any()]
    miss = [n for n in names if n not in ("simple", "main") and not cov_path(proc, n).exists()]
    if miss:
        raise SystemExit(f"缺少协方差 {miss}，请先运行 --stage covs")
    jobs = [(n, proc, ts, s) for n in names for ts in sources for s in seeds]
    rows, t0 = [], time.time()
    with Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(fit_job, jobs), 1):
            rows += r
            if r:
                print(f"  [{k}/{len(jobs)}] {r[0]['control']:<14s} {r[0]['test_source']:<15s} seed={r[0]['seed']} "
                      f"macro-AUROC {np.mean([x['auroc'] for x in r]):.4f}  ({(time.time() - t0) / 60:.1f} 分钟)",
                      flush=True)
    df = pd.DataFrame(rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "controls_per_class.csv", index=False)
    macro = df.groupby(["control", "test_source", "seed"]).auroc.mean().reset_index()
    per_src = macro.groupby(["control", "test_source"]).auroc.agg(["mean", "std"]).unstack("test_source")
    mean4 = macro.groupby(["control", "seed"]).auroc.mean().groupby("control").agg(["mean", "std"])
    tab = pd.DataFrame(index=names)
    for s in sources:
        tab[s] = [f"{per_src.loc[n, ('mean', s)]:.4f} ± {per_src.loc[n, ('std', s)]:.4f}" for n in names]
    tab["四源平均"] = [f"{mean4.loc[n, 'mean']:.4f} ± {mean4.loc[n, 'std']:.4f}" for n in names]
    base = mean4.loc["main", "mean"] if "main" in mean4.index else np.nan
    tab["相对主方法"] = [f"{mean4.loc[n, 'mean'] - base:+.4f}" for n in names]
    # 主方法相对各对照在 12 个 (测试源, 种子) 上是否都更好
    piv = macro.pivot_table(index=["test_source", "seed"], columns="control", values="auroc")
    tab["主方法更优的组数"] = [f"{int((piv['main'] > piv[n]).sum())}/{len(piv)}" if n != "main" else "" for n in names]
    tab.to_csv(out / "controls_summary.csv", encoding="utf-8-sig")
    print("\n" + tab.to_string())


# ================================================================ 3. R 波定位质量
def match_peaks(ref, det, tol):
    """贪心一对一匹配，返回 (TP, FP, FN, 匹配误差列表)。"""
    ref, det = np.sort(ref), np.sort(det)
    used = np.zeros(len(det), bool)
    tp, errs = 0, []
    for r in ref:
        if len(det) == 0:
            break
        d = np.abs(det - r).astype(float)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol:
            used[j] = True
            tp += 1
            errs.append(det[j] - r)
    return tp, len(det) - tp, len(ref) - tp, errs


def _rpeak_work(args):
    i, vl, src = args
    import neurokit2 as nk
    x = np.asarray(_X[i]).astype(np.float64)
    vl = int(vl)
    xf = highpass(x, vl)[C.INDEP_IDX]
    ours = detect_r(xf, vl) if vl > 30 else np.array([], int)
    lead2 = x[C.LEADS_12.index("II"), :vl]
    failed = 0
    try:
        # 100 Hz 下不做 50 Hz 工频陷波（已到奈奎斯特频率），只做 0.5–30 Hz 带通后交给 NeuroKit2 检测
        from scipy.signal import butter, sosfiltfilt
        clean = sosfiltfilt(butter(2, [0.5, 30], btype="bandpass", fs=C.FS, output="sos"), lead2)
        _, info = nk.ecg_peaks(clean, sampling_rate=C.FS, method="neurokit")
        ref = np.asarray(info["ECG_R_Peaks"], dtype=int)
    except Exception:
        ref, failed = np.array([], int), 1
    tp, fp, fn, errs = match_peaks(ref, ours, tol=round(0.05 * C.FS))
    return dict(idx=i, source=src, n_ref=len(ref), n_ours=len(ours), tp=tp, fp=fp, fn=fn, ref_failed=failed,
                med_abs_err_ms=float(np.median(np.abs(errs)) * 1000 / C.FS) if errs else np.nan)


def stage_rpeaks(proc, out, workers, n_per_source=500):
    try:
        import neurokit2  # noqa: F401
    except ImportError:
        raise SystemExit("需要 neurokit2：请先运行  pip install neurokit2")
    meta = pd.read_csv(f"{proc}/meta.csv")
    meta = drop_degenerate(meta, np.load(cov_path(proc, "main"), mmap_mode="r"), verbose=False)
    rng = np.random.default_rng(0)
    jobs = []
    for s in C.SOURCE_NAMES:
        idx = np.where((meta.source.values == s) & (meta.ok.values == 1))[0]
        if len(idx):
            for i in rng.choice(idx, min(n_per_source, len(idx)), replace=False):
                jobs.append((int(i), meta.valid_len.values[i], s))
    with Pool(workers, initializer=_init, initargs=(f"{proc}/X.npy",)) as pool:
        rows = pool.map(_rpeak_work, jobs, chunksize=16)
    df = pd.DataFrame(rows)
    out = Path(out)
    df.to_csv(out / "rpeak_agreement_records.csv", index=False)

    def agg(g):
        tp, fp, fn = g.tp.sum(), g.fp.sum(), g.fn.sum()
        se, ppv = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
        rec_f1 = 2 * g.tp / (2 * g.tp + g.fp + g.fn).clip(lower=1)
        return pd.Series(dict(n_records=len(g), sensitivity=se, ppv=ppv, f1=2 * se * ppv / max(se + ppv, 1e-9),
                              median_abs_err_ms=np.nanmedian(g.med_abs_err_ms),
                              frac_records_f1_ge_0_9=(rec_f1 >= 0.9).mean(),
                              frac_ref_lt_2_beats=(g.n_ref < 2).mean(), frac_ref_failed=g.ref_failed.mean(),
                              frac_ours_lt_2_beats=(g.n_ours < 2).mean()))
    tab = df.groupby("source").apply(agg)
    tab.loc["All"] = agg(df)
    if df.ref_failed.mean() > 0.05:
        print(f"[警告] 参考检测器在 {df.ref_failed.mean():.1%} 的记录上报错，请把日志发给 Claude")
    tab.round(4).to_csv(out / "rpeak_agreement_summary.csv", encoding="utf-8-sig")
    print("\nR 波定位与参考检测器（NeuroKit2，II 导联）的一致性（容差 ±50 ms）：\n" + tab.round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["covs", "fit", "rpeaks"], required=True)
    ap.add_argument("--proc", default=str(C.PROC_DIR))
    ap.add_argument("--out", default=str(C.RESULT_DIR / "controls"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--names", nargs="+", default=FIT_NAMES)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.stage == "covs":
        stage_covs(args.proc, args.workers)
    elif args.stage == "fit":
        stage_fit(args.proc, args.out, args.workers, args.names, args.seeds)
    else:
        stage_rpeaks(args.proc, args.out, args.workers)


if __name__ == "__main__":
    main()
