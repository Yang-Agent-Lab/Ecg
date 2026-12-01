"""第 3 步（实验 E1 + E2）：四折 LOSO × 3 种子 × 对齐方案 × 特征集。

输出 results/
  loso_per_class.csv   逐类指标
  loso_summary.csv     每 (测试源, 对齐, 特征集) 的宏平均，mean ± std（跨种子）
  loso_table.md        论文表格草稿
  coefs_whole.npz      'whole' 特征集的分类器系数（E5 导联对重要性用）

用法：python s03_run_loso.py                          # 全部
      python s03_run_loso.py --variants none test_rc --featsets whole
"""
import argparse
import time

import numpy as np
import pandas as pd

import config as C
from pipeline import drop_degenerate, run_fold


def load_all(proc):
    meta = pd.read_csv(f"{proc}/meta.csv")
    covs = np.load(f"{proc}/covs.npy")
    Y = np.load(f"{proc}/Y.npy")
    M = np.load(f"{proc}/M.npy")
    meta = drop_degenerate(meta, covs)
    return meta, covs, Y, M


def summarize(df):
    macro = (df.groupby(["test_source", "seed", "variant", "featset"])
               [["auroc", "f1", "precision", "recall"]].mean().reset_index())
    agg = macro.groupby(["test_source", "variant", "featset"]).agg(["mean", "std"])
    agg = agg.drop(columns="seed", level=0, errors="ignore")
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    # 跨四个测试源的平均
    over = (macro.groupby(["seed", "variant", "featset"])[["auroc", "f1", "precision", "recall"]]
                 .mean().groupby(["variant", "featset"]).agg(["mean", "std"]))
    over.columns = [f"{a}_{b}" for a, b in over.columns]
    over = over.reset_index().assign(test_source="Mean(4 sources)")
    return pd.concat([agg, over], ignore_index=True)


def to_markdown(summ):
    lines = ["| 测试源 | 对齐 | 特征集 | AUROC | F1 | Precision | Recall |",
             "|---|---|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        f = lambda k: f"{r[k + '_mean']:.4f} ± {0 if np.isnan(r[k + '_std']) else r[k + '_std']:.4f}"
        lines.append(f"| {r.test_source} | {r.variant} | {r.featset} | {f('auroc')} | {f('f1')} | "
                     f"{f('precision')} | {f('recall')} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default=str(C.PROC_DIR))
    ap.add_argument("--out", default=str(C.RESULT_DIR))
    ap.add_argument("--variants", nargs="+", default=C.ALIGN_VARIANTS)
    ap.add_argument("--featsets", nargs="+", default=C.FEATURE_SETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--C_grid", nargs="+", type=float, default=[0.1, 1.0])
    args = ap.parse_args()

    from pathlib import Path
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta, covs, Y, M = load_all(args.proc)

    rows, coef_store = [], {}
    for ts in C.SOURCE_NAMES:
        if (meta.source == ts).sum() == 0:
            continue
        for seed in args.seeds:
            for v in args.variants:
                t0 = time.time()
                r, ex = run_fold(covs, Y, M, meta, ts, seed, v, args.featsets, tuple(args.C_grid))
                rows += r
                if "whole" in ex["models"]:
                    coef_store[f"{ts}|{seed}|{v}"] = ex["models"]["whole"].coefs()
                mac = pd.DataFrame(r).groupby("featset").auroc.mean().round(4).to_dict()
                print(f"[{ts:>14s}] seed={seed} {v:<16s} macro-AUROC {mac}  ({time.time() - t0:.0f}s)")
                pd.DataFrame(rows).to_csv(out / "loso_per_class.csv", index=False)  # 边跑边存

    df = pd.DataFrame(rows)
    summ = summarize(df)
    summ.to_csv(out / "loso_summary.csv", index=False)
    (out / "loso_table.md").write_text(to_markdown(summ), encoding="utf-8")
    if coef_store:
        np.savez(out / "coefs_whole.npz", **coef_store)
    print("\n" + to_markdown(summ[summ.test_source == "Mean(4 sources)"]))


if __name__ == "__main__":
    main()
