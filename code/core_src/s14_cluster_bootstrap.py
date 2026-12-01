"""第一轮修订 · 统计：按患者整组重抽样的配对 bootstrap（B = 10,000）。

复用 s06 保存的测试集预测（results/bootstrap_predictions.npz，种子 42 的划分），不需要重新训练。
每次重抽样以患者为单位有放回抽取，同一患者的所有记录一起进入样本（PTB-XL 等存在一人多条记录）。
同时给出按记录重抽样的结果，便于对照。

p 值：双侧，p = min(1, 2·min(#{Δ* ≤ 0} + 1, #{Δ* ≥ 0} + 1) / (B + 1))，最小可报告值为 2/(B+1)。
报告时 p 写作“p ≤ 2/(B+1)”这一下限，而不是“p < 0.001”。

用法：python s14_cluster_bootstrap.py --B 10000 --workers 8
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from s06_bootstrap import COMPARISONS, macro_aucs


def boot_job(args):
    ts, name, a, b, Pa, Pb, Yt, Mt, groups, B, seed, mode = args
    fa, fb = macro_aucs(Pa, Yt, Mt), macro_aucs(Pb, Yt, Mt)
    classes = sorted(set(fa) & set(fb))
    n = len(Yt)

    def macro_diff(w):
        da = [fa[c][1](w[fa[c][0]]) for c in classes]
        db = [fb[c][1](w[fb[c][0]]) for c in classes]
        return np.nanmean(da) - np.nanmean(db)

    point = macro_diff(np.ones(n))
    codes, uniq = pd.factorize(groups)
    G = len(uniq)
    rng = np.random.default_rng(seed)
    diffs = np.empty(B)
    for k in range(B):
        if mode == "patient":
            w = np.bincount(rng.integers(0, G, G), minlength=G)[codes].astype(float)
        else:
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        diffs[k] = macro_diff(w)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2 * min((diffs <= 0).sum() + 1, (diffs >= 0).sum() + 1) / (B + 1))
    return dict(comparison=name, A=a, B=b, test_source=ts, resampling=mode, n_records=n, n_patients=G,
                n_classes=len(classes), delta_auroc=point, ci_low=lo, ci_high=hi, p_two_sided=p,
                p_floor=2 / (B + 1), n_boot=B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default=str(C.PROC_DIR))
    ap.add_argument("--res", default=str(C.RESULT_DIR))
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--modes", nargs="+", default=["patient", "record"])
    args = ap.parse_args()
    res = Path(args.res)
    pred_file = res / "bootstrap_predictions.npz"
    if not pred_file.exists():
        raise SystemExit(f"找不到 {pred_file}，请先运行 s06_bootstrap.py")
    Z = np.load(pred_file)
    meta = pd.read_csv(f"{args.proc}/meta.csv")
    Y, M = np.load(f"{args.proc}/Y.npy"), np.load(f"{args.proc}/M.npy")
    patient = (meta.source.astype(str) + "|" + meta.patient.astype(str)).values

    jobs = []
    for ts in C.SOURCE_NAMES:
        if f"{ts}|idx" not in Z:
            continue
        te = Z[f"{ts}|idx"]
        for mode in args.modes:
            for name, a, b in COMPARISONS:
                jobs.append((ts, name, a, b, Z[f"{ts}|{a}"], Z[f"{ts}|{b}"], Y[te], M[te], patient[te],
                             args.B, args.seed, mode))
    print(f"{len(jobs)} 个检验，B = {args.B}，{args.workers} 个工作进程", flush=True)
    t0, rows = time.time(), []
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(boot_job, jobs):
            rows.append(r)
            print(f"  {r['test_source']:<15s} {r['resampling']:<8s} {r['comparison']:<26s} Δ={r['delta_auroc']:+.4f} "
                  f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]  p={r['p_two_sided']:.5f}  "
                  f"({r['n_patients']} 名患者 / {r['n_records']} 条记录；{(time.time() - t0) / 60:.1f} 分钟)", flush=True)
    df = pd.DataFrame(rows)
    order = {n: i for i, (n, _, _) in enumerate(COMPARISONS)}
    df["_o"] = df.comparison.map(order)
    df = df.sort_values(["resampling", "_o", "test_source"]).drop(columns="_o")
    df.to_csv(res / "bootstrap_cluster_tests.csv", index=False, encoding="utf-8-sig")
    print(f"\n完成，用时 {(time.time() - t0) / 60:.1f} 分钟\n")
    print(df[["resampling", "comparison", "test_source", "n_patients", "delta_auroc", "ci_low", "ci_high",
              "p_two_sided"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
