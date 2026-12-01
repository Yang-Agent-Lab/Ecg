"""生成 Challenge-2021 格式的合成 ECG（.hea + .mat），只用于冒烟测试整条流程。

合成方式：三维心电偶极子（P/QRS/T 高斯波）投影到 I、II、V1–V6，再按 Einthoven/Goldberger
关系导出 III、aVR、aVL、aVF（因此 12 导联协方差秩 = 8，与真实数据一致）。
类别改变偶极子方向/宽度；数据源改变增益、导联投影扰动和噪声，以制造域偏移。

用法：python tests/make_synthetic.py --out data/raw/training --n 150
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.io import savemat

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

FS_SRC = 500


def rot(axis, ang):
    c, s = np.cos(ang), np.sin(ang)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


BASE_DIR = {"P": np.array([0.5, 0.8, 0.1]), "QRS": np.array([0.7, 0.7, -0.4]), "T": np.array([0.5, 0.7, -0.2])}
# 每类对 (QRS 方向旋转角, QRS 宽度倍数, T 方向翻转, 去掉 P)
CLASS_EFFECT = {
    "1AVB": (0.0, 1.0, False, False), "AF": (0.0, 1.0, False, True), "CD": (0.4, 1.4, False, False),
    "HYP": (-0.3, 1.0, False, False), "LBBB": (0.8, 2.0, True, False), "MI": (1.2, 1.0, True, False),
    "NORM": (0.0, 1.0, False, False), "PAC": (0.0, 1.0, False, False), "PVC": (1.0, 1.8, True, False),
    "RBBB": (-0.9, 1.8, False, False), "STTC": (0.0, 1.0, True, False),
}


def beat_vcg(t, labels, rng):
    rotz, wscale, tflip, nop = 0.0, 1.0, False, False
    for c in labels:
        a, w, f, p = CLASS_EFFECT[c]
        rotz += a
        wscale = max(wscale, w)
        tflip |= f
        nop |= p
    vcg = np.zeros((3, len(t)))
    amp_q = 1.0 * (1.6 if "HYP" in labels else 1.0)
    if not nop:
        vcg += 0.15 * BASE_DIR["P"][:, None] * np.exp(-((t + 0.16) / 0.025) ** 2)
    vcg += amp_q * (rot("z", rotz) @ BASE_DIR["QRS"])[:, None] * np.exp(-(t / (0.012 * wscale)) ** 2)
    tdir = -BASE_DIR["T"] if tflip else BASE_DIR["T"]
    vcg += 0.3 * tdir[:, None] * np.exp(-((t - 0.28) / 0.05) ** 2)
    return vcg


def synth_record(labels, dur, src_k, rng):
    n = int(dur * FS_SRC)
    vcg = np.zeros((3, n))
    hr = rng.uniform(55, 100)
    rr = 60 / hr
    tt = rng.uniform(0.3, 0.6)
    while tt < dur - 0.5:
        r = int(tt * FS_SRC)
        t = (np.arange(n) - r) / FS_SRC
        win = np.abs(t) < 0.6
        vcg[:, win] += beat_vcg(t[win], labels, rng)
        jitter = rng.uniform(-0.25, 0.25) if "AF" in labels else rng.uniform(-0.03, 0.03)
        tt += rr * (1 + jitter)
    # 8 个独立导联的投影（源相关扰动 → 域偏移）
    rs = np.random.default_rng(100 + src_k)
    Lp = np.array([[1, 0, 0], [0.5, 0.87, 0], [-0.3, 0.1, -0.9], [0, 0.2, -1], [0.4, 0.3, -0.8],
                   [0.8, 0.3, -0.4], [1, 0.3, 0], [1, 0.2, 0.3]])
    Lp = Lp @ rot("y", 0.25 * src_k) + 0.08 * rs.normal(size=Lp.shape)
    gain = [1.0, 0.7, 1.3, 0.9][src_k]
    I, II, V = (gain * (Lp @ vcg))[0], (gain * (Lp @ vcg))[1], (gain * (Lp @ vcg))[2:]
    leads = np.vstack([I, II, II - I, -(I + II) / 2, I - II / 2, II - I / 2, V])
    noise = [0.02, 0.03, 0.05, 0.04][src_k]
    leads += noise * rng.normal(size=leads.shape)
    leads += 0.1 * np.sin(2 * np.pi * 0.2 * np.arange(n) / FS_SRC + rng.uniform(0, 6))  # 基线漂移
    return leads


def write_record(path, sig_mv, dx_codes):
    path.parent.mkdir(parents=True, exist_ok=True)
    val = np.round(sig_mv * 1000).astype(np.int16)
    savemat(path.with_suffix(".mat"), {"val": val})
    name = path.stem
    lines = [f"{name} 12 {FS_SRC} {val.shape[1]}"]
    for k, lead in enumerate(C.LEADS_12):
        lines.append(f"{name}.mat 16+24 1000/mV 16 0 {val[k, 0]} 0 0 {lead}")
    lines += ["#Age: 60", "#Sex: Male", f"#Dx: {','.join(dx_codes)}", "#Rx: Unknown"]
    path.with_suffix(".hea").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.RAW_DIR / "training"))
    ap.add_argument("--n", type=int, default=150, help="每个子目录的记录数")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    classes = [c for c in C.CLASSES if c != "NORM"]
    for src_k, (source, subdirs) in enumerate(C.SOURCES.items()):
        for sd in subdirs:
            for j in range(args.n):
                k = rng.integers(0, 3)
                labs = list(rng.choice(classes, size=k, replace=False))
                if not labs:
                    labs = ["NORM"]
                dur = 10.0 if rng.random() > 0.15 else rng.uniform(6, 9.5)  # 部分短记录 → 测试补零
                sig = synth_record(labs, dur, src_k, rng)
                codes = [C.CLASS_SNOMED[c][0] for c in labs]
                prefix = "HR" if source == "PTB-XL" else sd[:2].upper()
                write_record(Path(args.out) / sd / "g1" / f"{prefix}{j + 1:05d}", sig, codes)
    print(f"已写入合成数据到 {args.out}")


if __name__ == "__main__":
    main()
