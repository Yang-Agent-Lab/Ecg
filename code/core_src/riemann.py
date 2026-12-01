"""SPD 流形上的基本运算（仿射不变黎曼度量 AIRM），只依赖 numpy。

所有函数都支持批量输入：形状 (..., n, n)。
"""
import numpy as np


# ------------------------------------------------------------- 矩阵函数
def _eig_fn(C, fn):
    w, V = np.linalg.eigh(C)
    return (V * fn(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def sqrtm(C):
    return _eig_fn(C, np.sqrt)


def invsqrtm(C):
    return _eig_fn(C, lambda w: 1.0 / np.sqrt(w))


def logm(C):
    return _eig_fn(C, np.log)


def expm_sym(S):
    return _eig_fn(S, np.exp)


def powm(C, p):
    return _eig_fn(C, lambda w: w ** p)


def ensure_spd(C, eps=1e-6):
    """对称化并把特征值下限抬到 eps·trace/n，保证数值正定。"""
    C = 0.5 * (C + np.swapaxes(C, -1, -2))
    n = C.shape[-1]
    tr = np.trace(C, axis1=-2, axis2=-1)[..., None]
    return _eig_fn(C, lambda w: np.maximum(w, eps * tr / n))


# ------------------------------------------------------------- 距离与均值
def distance_riemann(A, B):
    """δ_R(A,B) = ||log(A^{-1/2} B A^{-1/2})||_F，支持广播。"""
    Ai = invsqrtm(A)
    W = Ai @ B @ Ai
    w = np.linalg.eigvalsh(0.5 * (W + np.swapaxes(W, -1, -2)))
    return np.sqrt(np.sum(np.log(w) ** 2, axis=-1))


def mean_logeuclid(Cs, weights=None):
    L = logm(Cs)
    if weights is None:
        return expm_sym(L.mean(0))
    w = np.asarray(weights, float)
    return expm_sym(np.tensordot(w / w.sum(), L, axes=1))


def mean_riemann(Cs, tol=1e-7, maxiter=100, max_n=None, rng=None):
    """Karcher（Fréchet）均值，梯度下降；Log-Euclidean 均值作初值。

    max_n: 若给定且样本更多，则随机抽 max_n 个估计（速度考虑）。
    """
    Cs = np.asarray(Cs)
    if max_n is not None and len(Cs) > max_n:
        rng = np.random.default_rng(0) if rng is None else rng
        Cs = Cs[rng.choice(len(Cs), max_n, replace=False)]
    M = mean_logeuclid(Cs)
    for _ in range(maxiter):
        Ms, Mi = sqrtm(M), invsqrtm(M)
        Tm = logm(Mi @ Cs @ Mi).mean(0)
        M = Ms @ expm_sym(Tm) @ Ms
        if np.linalg.norm(Tm) < tol:
            break
    return 0.5 * (M + M.T)


# ------------------------------------------------------------- 对齐
def recenter(Cs, M):
    """C ↦ M^{-1/2} C M^{-1/2}，把参考点 M 移到单位阵。"""
    Mi = invsqrtm(M)
    return Mi @ Cs @ Mi


def dispersion_identity(Cs):
    """以单位阵为中心的离散度：mean ||log C||_F^2。"""
    L = logm(Cs)
    return np.mean(np.sum(L ** 2, axis=(-2, -1)))


def stretch(Cs, factor):
    """C ↦ C^factor（以单位阵为中心的测地拉伸），用于匹配离散度。"""
    return powm(Cs, factor)


# ------------------------------------------------------------- 切空间
def triu_weights(n):
    iu = np.triu_indices(n)
    w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return iu, w


def tangent_space(Cs, Cref):
    """把 SPD 矩阵映射到 Cref 处的切空间并向量化（非对角乘 √2，保持范数）。

    返回 (N, n(n+1)/2)。向量下标与 np.triu_indices(n) 一一对应。
    """
    n = Cs.shape[-1]
    Mi = invsqrtm(Cref)
    S = logm(Mi @ Cs @ Mi)
    iu, w = triu_weights(n)
    return S[..., iu[0], iu[1]] * w


def vec_to_sym(v, n):
    """tangent_space 的逆向量化（用于把系数映射回导联对矩阵）。"""
    iu, w = triu_weights(n)
    S = np.zeros(v.shape[:-1] + (n, n))
    S[..., iu[0], iu[1]] = v / w
    S[..., iu[1], iu[0]] = v / w
    return S
