"""第 2 步：为所有记录计算 8 导联协方差（整段 + P/QRS/ST-T），多进程。

输出 data/processed/covs.npy  (N, 4, 8, 8)，顺序 whole, P, QRS, STT
     data/processed/cov_info.csv  每条记录的波段回退标志、检测到的心拍数

用法：python s02_compute_covs.py --workers 8
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as C
from features import BAND_KEYS, record_covs

_X = None


def _init(path):
    global _X
    _X = np.load(path, mmap_mode="r")


def _work(args):
    i, vl = args
    r = record_covs(np.asarray(_X[i]), int(vl))
    return i, np.stack([r[k] for k in BAND_KEYS]), r["fallback"], r["n_beats"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default=str(C.PROC_DIR))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    meta = pd.read_csv(f"{args.proc}/meta.csv")
    n = len(meta)
    L = len(C.INDEP_IDX)
    covs = np.zeros((n, len(BAND_KEYS), L, L), dtype=np.float64)
    fb = np.zeros(n, dtype=np.int8)
    nb = np.zeros(n, dtype=np.int32)
    jobs = list(zip(range(n), meta.valid_len.values))
    with Pool(args.workers, initializer=_init, initargs=(f"{args.proc}/X.npy",)) as pool:
        for k, (i, c, f, b) in enumerate(pool.imap_unordered(_work, jobs, chunksize=256)):
            covs[i], fb[i], nb[i] = c, f, b
            if (k + 1) % 10000 == 0:
                print(f"  {k + 1}/{n}")
    np.save(f"{args.proc}/covs.npy", covs)
    pd.DataFrame({"idx": np.arange(n), "band_fallback": fb, "n_beats": nb}) \
        .to_csv(f"{args.proc}/cov_info.csv", index=False)
    print(f"完成。波段回退比例 {fb.mean():.2%}，中位心拍数 {np.median(nb):.0f}")


if __name__ == "__main__":
    main()
