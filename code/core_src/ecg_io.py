"""读取 Challenge-2021 格式的 WFDB 记录（.hea 头文件 + .mat 信号文件）。

只依赖 numpy / scipy，不需要 wfdb 包。
"""
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

import config as C


def parse_header(hea_path):
    """返回 dict：fs, n_samples, leads, gains, baselines, units, dx(list[str]), age, sex。"""
    lines = Path(hea_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    first = lines[0].split()
    n_leads = int(first[1])
    fs = float(first[2].split("/")[0])
    n_samples = int(first[3]) if len(first) > 3 else None

    leads, gains, baselines, units = [], [], [], []
    for ln in lines[1:1 + n_leads]:
        parts = ln.split()
        # 字段：file fmt gain[(baseline)][/units] resolution adczero initval checksum blocksize name
        gain_field = parts[2]
        unit = "mV"
        if "/" in gain_field:
            gain_field, unit = gain_field.split("/", 1)
        baseline = None
        if "(" in gain_field:
            g, b = gain_field.split("(")
            baseline = float(b.rstrip(")"))
            gain_field = g
        gain = float(gain_field) if float(gain_field) != 0 else 200.0  # WFDB 约定：0 → 200
        adczero = float(parts[4]) if len(parts) > 4 else 0.0
        leads.append(parts[-1])
        gains.append(gain)
        baselines.append(baseline if baseline is not None else adczero)
        units.append(unit)

    dx, age, sex = [], None, None
    for ln in lines[1 + n_leads:]:
        s = ln.lstrip("#").strip()
        key, _, val = s.partition(":")
        key = key.strip().lower()
        val = val.strip()
        if key == "dx":
            dx = [d.strip() for d in val.split(",") if d.strip()]
        elif key == "age":
            try:
                age = float(val)
            except ValueError:
                age = None
        elif key == "sex":
            sex = val
    return dict(fs=fs, n_samples=n_samples, leads=leads, gains=np.array(gains),
                baselines=np.array(baselines), units=units, dx=dx, age=age, sex=sex)


def _unit_scale_to_mv(unit):
    u = unit.lower().replace("µ", "u")
    if u in ("mv",):
        return 1.0
    if u in ("uv",):
        return 1e-3
    if u in ("v",):
        return 1e3
    return 1.0


def load_signal_mv(hea_path, hdr):
    """读取 .mat，换算成 mV，按标准 12 导联重排。返回 (12, n) 数组，缺失导联为 NaN。"""
    mat_path = Path(hea_path).with_suffix(".mat")
    raw = loadmat(mat_path)["val"].astype(np.float64)          # (n_leads, n)
    phys = (raw - hdr["baselines"][:, None]) / hdr["gains"][:, None]
    phys *= np.array([_unit_scale_to_mv(u) for u in hdr["units"]])[:, None]

    name_map = {l.lower(): i for i, l in enumerate(hdr["leads"])}
    out = np.full((12, phys.shape[1]), np.nan)
    for k, lead in enumerate(C.LEADS_12):
        j = name_map.get(lead.lower())
        if j is not None:
            out[k] = phys[j]
    return out


def interpolate_nan(sig):
    """逐导联线性插值修补 NaN；整条导联缺失则置 0。"""
    out = sig.copy()
    t = np.arange(sig.shape[1])
    for k in range(sig.shape[0]):
        bad = ~np.isfinite(out[k])
        if bad.all():
            out[k] = 0.0
        elif bad.any():
            out[k, bad] = np.interp(t[bad], t[~bad], out[k, ~bad])
    return out


def resample_to(sig, fs_in, fs_out=C.FS):
    if abs(fs_in - fs_out) < 1e-6:
        return sig
    frac = Fraction(fs_out / fs_in).limit_denominator(1000)
    # resample_poly 自带抗混叠 FIR
    return resample_poly(sig, frac.numerator, frac.denominator, axis=1)


def crop_or_pad(sig, T=C.T):
    """保留前 10 s；不足则末尾补零。返回 (sig, valid_len)。"""
    n = sig.shape[1]
    if n >= T:
        return sig[:, :T], T
    out = np.zeros((sig.shape[0], T))
    out[:, :n] = sig
    return out, n


def preprocess_record(hea_path):
    """完整预处理：读取 → mV → 插值 → 100 Hz → 10 s。返回 (x[12,T] float32, valid_len, hdr)。"""
    hdr = parse_header(hea_path)
    sig = load_signal_mv(hea_path, hdr)
    sig = interpolate_nan(sig)
    sig = resample_to(sig, hdr["fs"])
    x, valid = crop_or_pad(sig)
    return x.astype(np.float32), valid, hdr


def labels_from_dx(dx):
    y = np.zeros(C.N_CLASSES, dtype=np.int8)
    dxs = set(dx)
    for c, codes in enumerate(C.CLASS_SNOMED.values()):
        if dxs.intersection(codes):
            y[c] = 1
    return y
