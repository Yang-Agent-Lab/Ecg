"""统一的噪声评测协议：所有模型使用同一批测试记录、同一份噪声样本。

- 测试子集：对每个 (测试源, 种子)，用 default_rng(seed) 从测试集无放回抽 n_sub 条（与 s05 一致）。
- 噪声样本：由 (种子, 噪声类型, 强度) 唯一确定，与模型无关，因此不同模型看到完全相同的含噪信号。
- 噪声只加在有效段（补零段保持为 0），单位 mV，加在任何滤波/标准化之前。

噪声类型：
  gaussian   高斯白噪声，强度 = 标准差（mV）
  baseline   基线漂移：每个导联 3 个 0.05–0.5 Hz 正弦之和，归一化到峰值 1 后乘以强度（mV）
"""
import numpy as np

import config as C

KINDS = {"gaussian": 1, "baseline": 2}
LEVELS = {
    "gaussian": [0.0, 0.05, 0.1, 0.2, 0.3],
    "baseline": [0.0, 0.1, 0.25, 0.5, 1.0],
}


def test_subset(te, seed, n_sub=1000):
    rng = np.random.default_rng(seed)
    return te if len(te) <= n_sub else np.sort(rng.choice(te, n_sub, replace=False))


def add_noise(Xs, valid, kind, level, seed):
    """Xs: (n, 12, T) 原始信号副本；valid: (n,) 有效长度。返回加噪后的 float32 数组（不修改输入）。"""
    out = np.array(Xs, dtype=np.float32, copy=True)
    if level <= 0:
        return out
    rng = np.random.default_rng([int(seed), KINDS[kind], int(round(level * 1000))])
    n, L, T = out.shape
    t = np.arange(T) / C.FS
    for k in range(n):
        vl = int(valid[k])
        if vl <= 0:
            continue
        if kind == "gaussian":
            out[k, :, :vl] += rng.normal(0, level, size=(L, vl)).astype(np.float32)
        elif kind == "baseline":
            f = rng.uniform(0.05, 0.5, size=(L, 3))
            ph = rng.uniform(0, 2 * np.pi, size=(L, 3))
            a = rng.uniform(0.3, 1.0, size=(L, 3))
            w = np.einsum("lj,ljt->lt", a, np.sin(2 * np.pi * f[..., None] * t[None, None, :vl] + ph[..., None]))
            w /= np.maximum(np.abs(w).max(axis=1, keepdims=True), 1e-9)
            out[k, :, :vl] += (level * w).astype(np.float32)
        else:
            raise ValueError(kind)
    return out


def conditions():
    """[(kind, level), ...]，按类型、强度排序。"""
    return [(k, lv) for k in KINDS for lv in LEVELS[k]]
