"""BSPC 补充实验：配对 bootstrap 显著性检验。

对每个测试源（种子 42 的划分），重新训练下列配置并保存测试集预测：
  P_wb_none   整段+分波段，不对齐
  P_wb_rc     整段+分波段，train_rc（主方法）
  P_w_none    整段，不对齐
  P_w_rc      整段，train_rc
  P_b_rc      分波段，train_rc
然后对测试记录做 B 次有放回重采样（两个模型用同一组重采样），计算宏 AUROC 之差的
均值、95% 百分位置信区间和双侧 p 值。

用法：python s06_bootstrap.py --B 1000 --workers 8
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from pipeline import drop_degenerate, run_fold

CONFIGS = {  # 名称: (对齐, 特征集)
    "wb_none": ("none", "whole+bands"),
    "wb_rc": ("train_rc", "whole+bands"),
    "w_none": ("none", "whole"),
    "w_rc": ("train_rc", "whole"),
    "b_rc": ("train_rc", "bands"),
}
COMPARISONS = [  # (名称, A, B)：检验 A − B
    ("对齐效应（整段+分波段）", "wb_rc", "wb_none"),
    ("对齐效应（整段）", "w_rc", "w_none"),
    ("分波段 vs 整段（train_rc）", "b_rc", "w_rc"),
    ("整段+分波段 vs 分波段（train_rc）", "wb_rc", "b_rc"),
]


# ---------------------------------------------------------------- 加权 AUROC（O(n)，用于 bootstrap）
class FastAUC:
    """预先按得分排序并合并并列值；对任意非负权重 w 计算加权 AUROC。

    整数权重 w（每条记录被抽中的次数）给出的结果与对重采样数据调用 roc_auc_score 完全相同。
    """

    def __init__(self, score, y):
        order = np.argsort(score, kind="mergesort")
        s, self.y = score[order], y[order].astype(float)
        self.order = order
        _, self.start = np.unique(s, return_index=True)

    def __call__(self, w):
        w = w[self.order]
        gp = np.add.reduceat(w * self.y, self.start)
        gn = np.add.reduceat(w * (1 - self.y), self.start)
        W1, W0 = gp.sum(), gn.sum()
        if W1 == 0 or W0 == 0:
            return np.nan
        below = np.cumsum(gn) - gn
        return float(np.sum(gp * (below + 0.5 * gn)) / (W1 * W0))


def macro_aucs(P, Y, M):
    """返回 {c: FastAUC}，只含掩码为 1、正负都有、预测有效的类别。"""
    out = {}
    for c in range(C.N_CLASSES):
        m = (M[:, c] == 1) & np.isfinite(P[:, c])
        if m.sum() and len(np.unique(Y[m, c])) == 2:
            out[c] = (m, FastAUC(P[m, c], Y[m, c]))
    return out


def predict_job(args):
    proc, ts, seed = args
    meta = pd.read_csv(f"{proc}/meta.csv")
    covs = np.load(f"{proc}/covs.npy")
    meta = drop_degenerate(meta, covs, verbose=False)
    Y, M = np.load(f"{proc}/Y.npy"), np.load(f"{proc}/M.npy")
    preds = {}
    for v in ("none", "train_rc"):
        fss = sorted({fs for (vv, fs) in CONFIGS.values() if vv == v})
        _, ex = run_fold(covs, Y, M, meta, ts, seed, v, fss)
        te = ex["split"][2]
        from pipeline import tangent_features
        A = ex["aligner"].transform_test(covs[te])
        for name, (vv, fs) in CONFIGS.items():
            if vv == v:
                preds[name] = ex["models"][fs].predict_proba(tangent_features(A, ex["refs"], fs))
    return ts, te, preds


def boot_job(args):
    ts, name, a, b, Pa, Pb, Yt, Mt, B, seed = args
    fa, fb = macro_aucs(Pa, Yt, Mt), macro_aucs(Pb, Yt, Mt)
    classes = sorted(set(fa) & set(fb))
    n = len(Yt)
    point = np.mean([fa[c][1](fa[c][0][fa[c][0]].astype(float)) for c in classes]) - \
        np.mean([fb[c][1](fb[c][0][fb[c][0]].astype(float)) for c in classes])
    rng = np.random.default_rng(seed)
    diffs = np.empty(B)
    for k in range(B):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        da = [fa[c][1](w[fa[c][0]]) for c in classes]
        db = [fb[c][1](w[fb[c][0]]) for c in classes]
        diffs[k] = np.nanmean(da) - np.nanmean(db)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return dict(comparison=name, A=a, B=b, test_source=ts, n_records=n, n_classes=len(classes),
                delta_auroc=point, ci_low=lo, ci_high=hi, p_two_sided=max(p, 1.0 / B))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default=str(C.PROC_DIR))
    ap.add_argument("--out", default=str(C.RESULT_DIR))
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(f"{args.proc}/meta.csv")
    sources = [s for s in C.SOURCE_NAMES if (meta.source == s).any()]
    Y, M = np.load(f"{args.proc}/Y.npy"), np.load(f"{args.proc}/M.npy")

    t0 = time.time()
    with Pool(min(args.workers, len(sources))) as pool:
        res = pool.map(predict_job, [(args.proc, ts, args.seed) for ts in sources])
    print(f"预测完成（{(time.time() - t0) / 60:.1f} 分钟），开始 bootstrap（B={args.B}）", flush=True)
    np.savez_compressed(out / "bootstrap_predictions.npz",
                        **{f"{ts}|{k}": v for ts, te, p in res for k, v in p.items()},
                        **{f"{ts}|idx": te for ts, te, _ in res})

    jobs = []
    for ts, te, preds in res:
        for name, a, b in COMPARISONS:
            jobs.append((ts, name, a, b, preds[a], preds[b], Y[te], M[te], args.B, args.seed))
    with Pool(args.workers) as pool:
        rows = []
        for r in pool.imap_unordered(boot_job, jobs):
            rows.append(r)
            print(f"  {r['test_source']:<15s} {r['comparison']:<26s} Δ={r['delta_auroc']:+.4f} "
                  f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]  p={r['p_two_sided']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    order = {n: i for i, (n, _, _) in enumerate(COMPARISONS)}
    df = df.sort_values(["comparison", "test_source"], key=lambda s: s.map(order) if s.name == "comparison" else s)
    df.to_csv(out / "bootstrap_tests.csv", index=False, encoding="utf-8-sig")
    print(f"\n完成，用时 {(time.time() - t0) / 60:.1f} 分钟")
    print(df[["comparison", "test_source", "delta_auroc", "ci_low", "ci_high", "p_two_sided"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
