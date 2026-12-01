"""Development-only lead perturbations; no data loading or experiment entry point."""
import numpy as np

LEVELS = ((1., 1., 0.), (.7, 1.4, .075), (.5, 2., .15),
          (.33, 3., .225), (.25, 4., .30))


def matrices(n, level, seed):
    """Follow the historical affine sampler, including its rejection order."""
    lo, hi, c = LEVELS[level]
    if level == 0:
        return np.repeat(np.eye(8)[None, :, :], n, axis=0)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        if level in (1, 2):
            d = np.exp(rng.uniform(np.log(lo), np.log(hi), size=8))
        while True:
            if level in (3, 4):
                d = np.exp(rng.uniform(np.log(lo), np.log(hi), size=8))
            a = rng.normal(0., 1., size=(8, 8))
            np.fill_diagonal(a, 0.)
            w = np.diag(d) @ (np.eye(8) + c * a)
            if abs(np.linalg.det(w)) > 1e-2 and np.linalg.cond(w) < 20.:
                out.append(w)
                break
    return np.asarray(out)


def reconstruct(independent):
    """I, II, V1..V6 -> I, II, III, aVR, aVL, aVF, V1..V6."""
    x = np.asarray(independent)
    if x.shape[-2] != 8:
        raise ValueError('expected 8 independent leads')
    i, ii = x[..., 0, :], x[..., 1, :]
    return np.concatenate((x[..., :2, :], (ii-i)[..., None, :],
                           (-(i+ii)/2)[..., None, :], (i-ii/2)[..., None, :],
                           (ii-i/2)[..., None, :], x[..., 2:, :]), axis=-2)
