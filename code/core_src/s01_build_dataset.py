"""第 1 步：从 Challenge-2021 原始文件构建统一数据集。

输出（data/processed/）：
  X.npy      float32 memmap (N, 12, 1000)，单位 mV，未滤波
  Y.npy      int8 (N, 11) 多标签
  M.npy      int8 (N, 11) 标签可用性掩码（按源决定）
  meta.csv   每条记录的源、记录名、患者 ID、有效长度、原采样率、年龄、性别
  label_stats.csv  各源各类阳性数与掩码

用法：
  python s01_build_dataset.py --raw data/raw/training --workers 8
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from ecg_io import labels_from_dx, parse_header, preprocess_record


def find_records(raw_root):
    rows = []
    for source, subdirs in C.SOURCES.items():
        for sd in subdirs:
            base = Path(raw_root) / sd
            if not base.exists():
                print(f"[警告] 未找到 {base}，跳过")
                continue
            for hea in sorted(base.rglob("*.hea")):
                if hea.with_suffix(".mat").exists():
                    rows.append((source, sd, str(hea)))
    return rows


def ptbxl_patient_map(csv_path):
    if not Path(csv_path).exists():
        return None
    df = pd.read_csv(csv_path, usecols=["ecg_id", "patient_id"])
    return dict(zip(df.ecg_id.astype(int), df.patient_id.astype(int)))


def patient_id(source, subdir, record, pmap):
    if source == "PTB-XL" and pmap is not None and record.upper().startswith("HR"):
        try:
            return f"PTB-XL_p{pmap[int(record[2:])]}"
        except (KeyError, ValueError):
            pass
    # 其他源头文件中没有患者 ID → 以记录为单位（Chapman/Ningbo 基本一人一条）
    return f"{subdir}_{record}"


def _work(args):
    i, hea = args
    try:
        x, valid, hdr = preprocess_record(hea)
        return i, x, valid, hdr, None
    except Exception as e:  # noqa: BLE001
        return i, None, 0, None, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(C.RAW_DIR / "training"))
    ap.add_argument("--out", default=str(C.PROC_DIR))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit_per_source", type=int, default=0, help="调试用，0=全部")
    ap.add_argument("--min_pos", type=int, default=C.MIN_POS_FOR_MASK, help="某源某类阳性数低于此值则掩码排除")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = find_records(args.raw)
    if args.limit_per_source:
        df = pd.DataFrame(recs, columns=["source", "subdir", "hea"])
        df = df.groupby("source", group_keys=False).head(args.limit_per_source)
        recs = list(df.itertuples(index=False, name=None))
    n = len(recs)
    if n == 0:
        raise SystemExit("没有找到任何记录，请检查 --raw 路径")
    print(f"共 {n} 条记录")

    X = np.lib.format.open_memmap(out / "X.npy", mode="w+", dtype=np.float32, shape=(n, 12, C.T))
    Y = np.zeros((n, C.N_CLASSES), dtype=np.int8)
    pmap = ptbxl_patient_map(C.PTBXL_DB_CSV)
    if pmap is None:
        print("[提示] 未找到 ptbxl_database.csv，PTB-XL 以记录为单位划分（建议下载以按患者划分）")

    meta = [None] * n
    failed = []
    with Pool(args.workers) as pool:
        for k, (i, x, valid, hdr, err) in enumerate(
                pool.imap_unordered(_work, [(i, r[2]) for i, r in enumerate(recs)], chunksize=64)):
            source, subdir, hea = recs[i]
            record = Path(hea).stem
            if err is not None:
                failed.append((hea, err))
                X[i] = 0
                meta[i] = dict(source=source, subdir=subdir, record=record,
                               patient=patient_id(source, subdir, record, pmap),
                               valid_len=0, fs_orig=np.nan, age=np.nan, sex="", ok=0)
                continue
            X[i] = x
            Y[i] = labels_from_dx(hdr["dx"])
            meta[i] = dict(source=source, subdir=subdir, record=record,
                           patient=patient_id(source, subdir, record, pmap),
                           valid_len=valid, fs_orig=hdr["fs"], age=hdr["age"],
                           sex=hdr["sex"], ok=1)
            if (k + 1) % 5000 == 0:
                print(f"  {k + 1}/{n}")
    X.flush()

    meta = pd.DataFrame(meta)
    meta.insert(0, "idx", np.arange(n))

    # 标签可用性掩码：某源某类阳性数不足 → 该源该类不参与训练和评估
    stats, M = [], np.zeros_like(Y)
    for s in C.SOURCE_NAMES:
        sel = (meta.source == s).values & (meta.ok == 1).values
        npos = Y[sel].sum(0)
        avail = (npos >= args.min_pos).astype(np.int8)
        M[sel] = avail
        for c, name in enumerate(C.CLASSES):
            stats.append(dict(source=s, cls=name, n_records=int(sel.sum()),
                              n_pos=int(npos[c]), available=int(avail[c])))
    stats = pd.DataFrame(stats)

    np.save(out / "Y.npy", Y)
    np.save(out / "M.npy", M)
    meta.to_csv(out / "meta.csv", index=False)
    stats.to_csv(out / "label_stats.csv", index=False)
    if failed:
        pd.DataFrame(failed, columns=["hea", "error"]).to_csv(out / "failed.csv", index=False)
        print(f"[警告] {len(failed)} 条记录读取失败，见 failed.csv")

    print("\n各源各类阳性数（* 表示被掩码排除）：")
    piv = stats.assign(v=lambda d: d.n_pos.astype(str) + np.where(d.available == 1, "", "*")) \
               .pivot(index="cls", columns="source", values="v").loc[C.CLASSES]
    print(piv.to_string())


if __name__ == "__main__":
    main()
