"""由预处理后的 ECG 计算 8 导联 SPD 协方差：整段 + R 波锚定的 P / QRS / ST-T 波段。"""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt
from sklearn.covariance import ledoit_wolf

import config as C
from riemann import ensure_spd

_SOS_HP = butter(2, C.HP_CUTOFF, btype="highpass", fs=C.FS, output="sos")


def highpass(x, valid_len):
    """x: (L, T)。只在有效段滤波，补零段保持 0。"""
    out = np.zeros_like(x, dtype=np.float64)
    if valid_len > 30:
        out[:, :valid_len] = sosfiltfilt(_SOS_HP, x[:, :valid_len].astype(np.float64), axis=1)
    return out


def lw_cov(Z):
    """Z: (L, n) → Ledoit–Wolf 收缩协方差 (L, L)，并保证 SPD。"""
    cov, _ = ledoit_wolf(Z.T)
    return ensure_spd(cov)


def sample_cov(Z):
    """Z: (L, n) → 样本协方差（零均值，不收缩），并保证 SPD（消融实验用）。"""
    Z = Z - Z.mean(axis=1, keepdims=True)
    return ensure_spd(Z @ Z.T / max(Z.shape[1] - 1, 1))


ESTIMATORS = {"lw": lw_cov, "sample": sample_cov}


def detect_r(x, valid_len):
    """多导联能量法检测 R 峰（对导联极性不敏感）。x: (L, T) 已高通。"""
    v = x[:, :valid_len]
    e = np.sum(np.diff(v, axis=1) ** 2, axis=0)
    e = uniform_filter1d(e, size=5)  # ~50 ms 平滑
    if e.max() <= 0:
        return np.array([], dtype=int)
    thr = 0.3 * np.percentile(e, 98)
    peaks, _ = find_peaks(e, height=thr, distance=int(0.3 * C.FS))
    # 能量峰在 diff 上，回到原信号在 ±3 点内找 |x| 最大处
    amp = np.sum(np.abs(v), axis=0)
    out = []
    for p in peaks:
        lo, hi = max(0, p - 3), min(valid_len, p + 4)
        out.append(lo + int(np.argmax(amp[lo:hi])))
    return np.unique(np.array(out, dtype=int))


def band_samples(x, r_peaks, valid_len, window):
    a, b = window
    segs = [x[:, r + a:r + b] for r in r_peaks if r + a >= 0 and r + b <= valid_len]
    if not segs:
        return None, 0
    return np.concatenate(segs, axis=1), len(segs)


def record_covs(x12, valid_len, noise_sigma=0.0, rng=None, leads=None, estimator="lw", windows=None):
    """单条记录 → dict(whole, P, QRS, STT) 各为 SPD 矩阵，以及波段回退标志。

    noise_sigma > 0 时在滤波前对有效段加高斯白噪声（单位 mV），用于鲁棒性实验 E4。
    leads / estimator / windows 仅供消融实验改动；默认即主方法（8 个独立导联、Ledoit–Wolf、
    config.BAND_WINDOWS）。R 波检测始终在 8 个独立导联上进行，保证各消融的心拍位置一致。
    """
    leads = C.INDEP_IDX if leads is None else list(leads)
    windows = C.BAND_WINDOWS if windows is None else windows
    est = ESTIMATORS[estimator]
    x_all = x12.astype(np.float64)
    if noise_sigma > 0:
        rng = np.random.default_rng() if rng is None else rng
        x_all = x_all.copy()
        x_all[:, :valid_len] += rng.normal(0, noise_sigma, size=(x_all.shape[0], valid_len))
    xf_all = highpass(x_all, valid_len)
    xf_det = xf_all[C.INDEP_IDX]
    xf = xf_all[leads]
    vl = max(valid_len, 16)
    whole = est(xf[:, :vl])

    res = {"whole": whole}
    r = detect_r(xf_det, valid_len) if valid_len > 30 else np.array([], int)
    fallback = 0
    for name, win in windows.items():
        Z, nb = band_samples(xf, r, valid_len, win)
        if Z is None or nb < 2 or Z.shape[1] < 2 * len(C.INDEP_IDX):
            res[name] = whole           # 心拍太少 → 用整段协方差回退
            fallback = 1
        else:
            res[name] = est(Z)
    res["fallback"] = fallback
    res["n_beats"] = len(r)
    return res


BAND_KEYS = ["whole"] + list(C.BAND_WINDOWS.keys())   # whole, P, QRS, STT


def covs_for_indices(X, valid, idx, noise_sigma=0.0, seed=0):
    """批量计算（单进程）。返回 covs: (len(idx), 4, 8, 8)，fallback: (len(idx),)。"""
    rng = np.random.default_rng(seed)
    L = len(C.INDEP_IDX)
    covs = np.zeros((len(idx), len(BAND_KEYS), L, L))
    fb = np.zeros(len(idx), dtype=np.int8)
    for k, i in enumerate(idx):
        r = record_covs(np.asarray(X[i]), int(valid[i]), noise_sigma, rng)
        for b, key in enumerate(BAND_KEYS):
            covs[k, b] = r[key]
        fb[k] = r["fallback"]
    return covs, fb
