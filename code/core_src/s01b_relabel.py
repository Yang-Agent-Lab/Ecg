"""只根据 .hea 头文件重新生成标签（Y、M、label_stats），不改动信号和协方差。

在修改 config.CLASS_SNOMED 之后使用。头文件不在本地时会自动只下载头文件（约 90 MB）。

用法：python s01b_relabel.py
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from ecg_io import labels_from_dx, parse_header


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(C.RAW_DIR / "training"))
    ap.add_argument("--proc", default=str(C.PROC_DIR))
    ap.add_argument("--min_pos", type=int, default=C.MIN_POS_FOR_MASK)
    args = ap.parse_args()

    meta = pd.read_csv(f"{args.proc}/meta.csv")
    raw = Path(args.raw)

    def index_headers():
        idx = {}
        if raw.exists():
            for h in raw.rglob("*.hea"):
                idx[(h.parent.parent.name, h.stem)] = h
        return idx

    idx = index_headers()
    missing = sum((sd, r) not in idx for sd, r in zip(meta.subdir, meta.record))
    if missing:
        print(f"本地缺少 {missing} 个头文件，开始只下载头文件…", flush=True)
        rc = subprocess.run([sys.executable, str(Path(__file__).parent / "download_data.py"),
                             "--headers_only", "--skip_ptbxl_csv", "--out", str(raw.parent)]).returncode
        if rc not in (0, 1):
            raise SystemExit(f"头文件下载失败（退出码 {rc}），请检查网络后重试")
        idx = index_headers()

    Y_old = np.load(f"{args.proc}/Y.npy")
    Y = np.zeros_like(Y_old)
    lost = 0
    for i, (sd, r) in enumerate(zip(meta.subdir, meta.record)):
        h = idx.get((sd, r))
        if h is None:
            lost += 1
            Y[i] = Y_old[i]      # 找不到头文件则保留旧标签
            continue
        Y[i] = labels_from_dx(parse_header(h)["dx"])
    if lost:
        print(f"[警告] {lost} 条记录找不到头文件，沿用旧标签")

    stats, M = [], np.zeros_like(Y)
    for s in C.SOURCE_NAMES:
        sel = (meta.source == s).values & (meta.ok == 1).values
        npos = Y[sel].sum(0)
        avail = (npos >= args.min_pos).astype(np.int8)
        M[sel] = avail
        npos_old = Y_old[sel].sum(0)
        for c, name in enumerate(C.CLASSES):
            stats.append(dict(source=s, cls=name, n_records=int(sel.sum()), n_pos=int(npos[c]),
                              n_pos_before=int(npos_old[c]), available=int(avail[c])))
    stats = pd.DataFrame(stats)
    np.save(f"{args.proc}/Y.npy", Y)
    np.save(f"{args.proc}/M.npy", M)
    stats.to_csv(f"{args.proc}/label_stats.csv", index=False)

    print("\n各源各类阳性数：修改前 → 修改后（* 表示被掩码排除）")
    stats["v"] = (stats.n_pos_before.astype(str) + " → " + stats.n_pos.astype(str)
                  + np.where(stats.available == 1, "", "*"))
    print(stats.pivot(index="cls", columns="source", values="v").loc[C.CLASSES].to_string())


if __name__ == "__main__":
    main()
