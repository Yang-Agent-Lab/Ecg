"""Causal StreamSPD and matched Euclidean stream kernels."""
import numpy as np
from numba import njit

FS = 257
WINDOW = round(.30 * FS)
ETA = -np.expm1(-.10 / 30)
SHRINK = .001


@njit(cache=True)
def corr(cov):
    scale = 1 / np.sqrt(np.diag(cov))
    return np.ascontiguousarray(scale[:, None] * cov * scale[None, :])


@njit(cache=True)
def spectrum(current, invroot):
    white = invroot @ current @ invroot.T
    return np.linalg.eigh((white + white.T) * .5)


@njit(cache=True)
def quotient_objective(log_scale, current, root, invroot):
    scale = np.exp(log_scale)
    values, vectors = spectrum(corr_scale(current, scale), invroot)
    if values[0] <= 0:
        return np.inf, np.zeros(len(log_scale))
    logs = np.log(values)
    log_white = (vectors * logs) @ vectors.T
    gradient = 4 * np.diag(root @ log_white @ invroot).copy()
    return logs @ logs, gradient


@njit(cache=True)
def corr_scale(current, scale):
    return np.ascontiguousarray(scale[:, None] * current * scale[None, :])


@njit(cache=True)
def stable_quotient_objective(log_scale, current_root, root, invroot):
    factor = np.ascontiguousarray(np.exp(log_scale)[:, None] * current_root)
    vectors, singular, _ = np.linalg.svd(invroot @ factor)
    logs = 2. * np.log(singular)
    log_white = (vectors * logs) @ vectors.T
    gradient = 4. * np.diag(root @ log_white @ invroot).copy()
    return logs @ logs, gradient


@njit(cache=True)
def polish_alignment(current, root, invroot, start):
    # Forming the whitened covariance squares its condition number. Use
    # singular values of the whitened Cholesky factor when line search stalls.
    current_root = np.linalg.cholesky(current)
    x = start.copy()
    value, grad = stable_quotient_objective(x, current_root, root, invroot)
    basis = np.eye(len(start))
    for _ in range(80):
        residual = np.max(np.abs(grad))
        if residual <= 1e-5:
            return corr_scale(current, np.exp(x)), x
        hessian = np.empty((len(start), len(start)))
        for i in range(len(start)):
            delta = 1e-4 * basis[i]
            _, plus = stable_quotient_objective(x+delta, current_root, root, invroot)
            _, minus = stable_quotient_objective(x-delta, current_root, root, invroot)
            hessian[:, i] = (plus-minus) / 2e-4
        hessian = (hessian + hessian.T) * .5
        smallest = np.linalg.eigvalsh(hessian)[0]
        direction = np.linalg.solve(hessian + max(0., .01-smallest)*basis, -grad)
        slope = direction @ grad
        step = 1.
        for _ in range(45):
            trial = x + step * direction
            if np.max(np.abs(trial)) < 8 and np.max(trial)-np.min(trial) < 8:
                trial_value, trial_grad = stable_quotient_objective(trial, current_root, root, invroot)
                if trial_value <= value + 1e-4*step*slope or (
                    abs(trial_value-value) < 2e-12 and np.linalg.norm(trial_grad) < np.linalg.norm(grad)
                ):
                    break
            step *= .5
        else:
            print("quotient polish line search residual", residual, value)
            raise ValueError("Stable correlation alignment line search failed")
        x, value, grad = trial, trial_value, trial_grad
    print("quotient polish residual", np.max(np.abs(grad)), value)
    raise ValueError("Stable correlation alignment did not converge")


@njit(cache=True)
def align_corr(current, root, invroot, start):
    """Minimize squared AIRM over the positive-diagonal fiber in log coordinates."""
    x = start.copy()
    hessian_inv = np.eye(len(x))
    value, grad = quotient_objective(x, current, root, invroot)
    if not np.isfinite(value):
        x = np.zeros(len(start))
        value, grad = quotient_objective(x, current, root, invroot)
    for _ in range(100):
        if not np.isfinite(value):
            return polish_alignment(current, root, invroot, np.zeros(len(start)))
        if np.max(np.abs(grad)) <= 1e-5:
            return corr_scale(current, np.exp(x)), x
        direction = -hessian_inv @ grad
        slope = direction @ grad
        step = 1.
        for _ in range(40):
            trial = x + step * direction
            if np.max(np.abs(trial)) < 8 and np.max(trial)-np.min(trial) < 8:
                trial_value, trial_grad = quotient_objective(trial, current, root, invroot)
                if trial_value <= value + 1e-4 * step * slope or (
                    abs(trial_value-value) < 2e-12 and np.linalg.norm(trial_grad) < np.linalg.norm(grad)
                ):
                    break
            step *= .5
        else:
            return polish_alignment(current, root, invroot, x)
        shift = trial - x
        y = trial_grad - grad
        curvature = shift @ y
        if curvature > 1e-20:
            transition = np.eye(len(x)) - np.outer(shift, y) / curvature
            hessian_inv = transition @ hessian_inv @ transition.T + np.outer(shift, shift) / curvature
        else:
            hessian_inv = np.eye(len(x))
        x, value, grad = trial, trial_value, trial_grad
    return polish_alignment(current, root, invroot, x)


@njit(cache=True)
def geo_step(current, baseline, good, use_quotient, start, shared_fraction=-1.):
    root = np.linalg.cholesky(baseline)
    invroot = np.linalg.inv(root)
    if use_quotient:
        current, start = align_corr(current, root, invroot, start)
    values, vectors = spectrum(current, invroot)
    if values[0] <= 0:
        raise ValueError("Nonpositive streaming covariance spectrum")
    logs = np.log(values)
    score = np.sqrt(logs @ logs)
    if good:
        fraction = shared_fraction if shared_fraction >= 0. else anomaly_fraction(score)
        basis = root @ vectors
        new = (basis * np.exp(fraction * logs)) @ basis.T
        baseline = corr(new) if use_quotient else (new + new.T) * .5
    return score, baseline, start


@njit(cache=True)
def anomaly_fraction(score):
    return ETA * np.exp(-.5 * (score / 3.) ** 2)


@njit(cache=True)
def euc_step(current, baseline, fraction):
    difference = current - baseline
    return np.sqrt(np.sum(difference ** 2)), baseline + fraction * difference


@njit(cache=True)
def collect_windows(signal, high_frequency, stop_samples):
    d = signal.shape[1]
    covariances = np.empty((len(stop_samples), d, d))
    wave = np.empty((len(stop_samples), 3 * d))
    high_ratio = np.empty(len(stop_samples))
    for i, stop in enumerate(stop_samples):
        part = signal[stop - WINDOW:stop]
        high = high_frequency[stop - WINDOW:stop]
        centered = part - np.sum(part, axis=0) / WINDOW
        cov = np.ascontiguousarray(centered.T) @ centered / (WINDOW - 1)
        covariances[i] = (cov + cov.T) * .5
        energy = np.sqrt(np.diag(cov))
        wave[i, :d] = energy
        for lead in range(d):
            wave[i, d + lead] = np.max(np.abs(centered[:, lead]))
            wave[i, 2 * d + lead] = np.max(np.abs(centered[:, lead])) / max(energy[lead], 1e-15)
        high_ratio[i] = np.sum(high ** 2) / max(np.sum(centered ** 2), 1e-30)
    return covariances, wave, high_ratio


@njit(cache=True)
def geometry_and_gate(cov, reference_logdet, high_ratio):
    values = np.linalg.eigvalsh(cov)
    if values[0] <= 0 or values[-1] >= 1e4 * values[0]:
        return False, reference_logdet
    logdet = np.sum(np.log(values))
    good = abs(logdet - reference_logdet) <= 10. and high_ratio <= .50
    if good:
        reference_logdet += ETA * (logdet - reference_logdet)
    return good, reference_logdet


@njit(cache=True)
def initialize(covariances):
    # Use the first full-rank available covariance as a common causal reference.
    for i in range(len(covariances)):
        cov = covariances[i]
        values = np.linalg.eigvalsh(cov)
        if values[0] > 0 and values[-1] < 1e4 * values[0]:
            return i, cov, np.sum(np.log(values))
    raise ValueError("No positive-definite initial covariance")


@njit(cache=True)
def streaming(covariances, wave, high_ratio):
    first, reference, logdet = initialize(covariances)
    d = reference.shape[0]
    eye = np.eye(d)
    base_airm = reference.copy()
    base_nosqi = reference.copy()
    base_euc = reference.copy()
    base_trace = reference / np.trace(reference)
    base_quotient = (1. - SHRINK) * corr(reference) + SHRINK * eye
    base_corr = base_quotient.copy()
    base_wave = wave[first].copy()
    corr_start = np.zeros(d)
    initial_scale = np.maximum(np.abs(base_wave), 1e-12)
    base_wave = base_wave / initial_scale
    out = np.zeros((len(covariances), 7))
    gate = np.zeros(len(covariances), dtype=np.bool_)
    for i in range(first + 1, len(covariances)):
        raw = covariances[i]
        good, logdet = geometry_and_gate(raw, logdet, high_ratio[i])
        gate[i] = good
        current = (1. - SHRINK) * raw + SHRINK * reference
        raw_diag = np.diag(raw)
        # Diagonal dropouts get the scale-free identity as fallback for that lead.
        invscale = np.zeros(d)
        live = raw_diag > 1e-30
        invscale[live] = 1. / np.sqrt(raw_diag[live])
        norm_corr = (1. - SHRINK) * corr_scale(raw, invscale) + SHRINK * eye
        norm_corr += np.diag((1. - SHRINK) * (~live).astype(np.float64))
        out[i, 0], base_airm, _ = geo_step(current, base_airm, good, False, corr_start)
        fraction = anomaly_fraction(out[i, 0]) if good else 0.
        out[i, 1], base_quotient, corr_start = geo_step(
            norm_corr, base_quotient, good, True, corr_start, fraction
        )
        out[i, 2], base_nosqi, _ = geo_step(current, base_nosqi, True, False, corr_start)
        out[i, 3], base_euc = euc_step(current, base_euc, fraction)
        out[i, 4], base_trace = euc_step(current / np.trace(current), base_trace, fraction)
        out[i, 5], base_corr = euc_step(norm_corr, base_corr, fraction)
        out[i, 6], base_wave = euc_step(wave[i] / initial_scale, base_wave, fraction)
    return out, gate, first
