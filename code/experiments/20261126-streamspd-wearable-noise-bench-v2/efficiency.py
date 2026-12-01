"""Single-core AIRM CPU measurement and counted analytic eigenpair prototype."""
from collections import Counter
import json
import math
import os
import resource
from time import process_time_ns

import numpy as np

from run import DIR, FS, HF, HP, INCART, LEADS, STOP, load_noise, perturb, standardized_noise, wfdb
from scipy.signal import sosfilt
from stream import WINDOW, collect_windows, geo_step, geometry_and_gate, initialize
from numba import njit


class Arithmetic:
    """Represent a scalar and count precisely the executed floating-point operations."""
    counts = Counter()

    def __init__(self, value):
        self.value = float(value)

    def operation(self, name, other, func):
        self.counts[name] += 1
        return Arithmetic(func(self.value, other.value if isinstance(other, Arithmetic) else other))

    def __add__(self, other):
        return self.operation("add", other, lambda a, b: a+b)

    def __sub__(self, other):
        return self.operation("sub", other, lambda a, b: a-b)

    def __mul__(self, other):
        return self.operation("mul", other, lambda a, b: a*b)

    def __truediv__(self, other):
        return self.operation("div", other, lambda a, b: a/b)

    def __neg__(self):
        self.counts["neg"] += 1
        return Arithmetic(-self.value)

    def fn(self, name):
        self.counts[name] += 1
        return Arithmetic(getattr(math, name)(self.value))

    def nonnegative(self):
        return self if self.value >= 0. else Arithmetic(0.)

    def unit_interval(self):
        return self if -1. <= self.value <= 1. else Arithmetic(max(-1., min(1., self.value)))


def dot(a, b):
    acc = a[0]*b[0]
    for x, y in zip(a[1:], b[1:]):
        acc = acc + x*y
    return acc


def matmul(a, b):
    return [[dot(row, column) for column in zip(*b)] for row in a]


def trace(a):
    diagonal = [row[i] for i, row in enumerate(a)]
    acc = diagonal[0]
    for value in diagonal[1:]:
        acc = acc + value
    return acc


def shift(a, v):
    return [[x-v if i == j else x for j, x in enumerate(row)] for i, row in enumerate(a)]


def cubic(p, q):
    """Roots of x³ + p x + q, for three real roots."""
    r = (-p / 3.).nonnegative().fn("sqrt")
    if r.value <= 1e-16:
        return [Arithmetic(0.)] * 3
    t = (-q / (r*r*r*2.)).unit_interval().fn("acos") / 3.
    return [r * 2. * (t - 2.*math.pi*k/3.).fn("cos") for k in range(3)]


def closed_eigh(a):
    """Analytic characteristic roots and spectral projection eigenvectors.

    The polynomial coefficients are evaluated after shifting by the mean
    eigenvalue. Repeated numerical roots share a spectral projector.
    """
    d = len(a)
    assert d in (3, 4)
    a = [[Arithmetic(x) for x in row] for row in a]
    mean = trace(a) / d
    b = shift(a, mean)
    b2 = matmul(b, b)
    b3 = matmul(b2, b)
    p = -trace(b2) / 2.
    q = -trace(b3) / 3.
    if d == 3:
        values = [x + mean for x in cubic(p, q)]
    else:
        b4 = matmul(b2, b2)
        r = p*p/2. - trace(b4)/4.
        if abs(q.value) <= 1e-15 * max(1., abs(p.value)**1.5):
            z = (p*p-r*4.).nonnegative().fn("sqrt")
            u = ((-p+z)/2.).nonnegative().fn("sqrt")
            v = ((-p-z)/2.).nonnegative().fn("sqrt")
            values = [mean-u, mean-v, mean+v, mean+u]
        else:
            # Ferrari factorization with the largest root of its resolvent cubic.
            a2 = p*2.
            a1 = p*p-r*4.
            a0 = -q*q
            cp = a1-a2*a2/3.
            cq = a2*a2*a2*(2./27.)-a2*a1/3.+a0
            m = max(cubic(cp, cq), key=lambda x: x.value)-a2/3.
            u = m.nonnegative().fn("sqrt")
            n = (p+m-q/u)/2.
            s = (p+m+q/u)/2.
            z = (m-n*4.).nonnegative().fn("sqrt")
            w = (m-s*4.).nonnegative().fn("sqrt")
            values = [mean+(-u-z)/2., mean+(-u+z)/2., mean+(u-w)/2., mean+(u+w)/2.]
    values.sort(key=lambda x: x.value)
    tol = 1e-7 * max(1e-12, max(abs(x.value) for x in values))
    clusters = []
    for val in values:
        if clusters and abs(clusters[-1][-1].value - val.value) <= tol:
            clusters[-1].append(val)
        else:
            clusters.append([val])
    eigenvectors = []
    for cluster in clusters:
        others = [shift(a, c[0]) for c in clusters if c is not cluster]
        projector = others[0] if others else [[Arithmetic(i == j) for j in range(d)] for i in range(d)]
        for other in others[1:]:
            projector = matmul(projector, other)
        vectors = []
        for _ in cluster:
            candidates = []
            for col in zip(*projector):
                candidate = list(col)
                for vec in vectors:
                    projection = dot(candidate, vec)
                    candidate = [x-projection*y for x, y in zip(candidate, vec)]
                candidates.append((dot(candidate, candidate), candidate))
            norm2, top = max(candidates, key=lambda x: x[0].value)
            norm = norm2.fn("sqrt")
            vectors.append([x/norm for x in top])
        eigenvectors.extend(vectors)
    return np.array([x.value for x in values]), np.array([[x.value for x in v] for v in eigenvectors]).T


@njit(cache=True)
def measure_airm(filt, high, stop):
    cov, _, ratio = collect_windows(filt, high, stop)
    first, reference, ld = initialize(cov)
    base = reference.copy()
    score = 0.
    for i in range(first + 1, len(cov)):
        raw = cov[i]
        good, ld = geometry_and_gate(raw, ld, ratio[i])
        c = .999*raw + .001*reference
        value, base, _ = geo_step(c, base, good, False, np.empty(0))
        score += value
    return score


def arithmetic_audit(cov, d):
    rng = np.random.default_rng(9014+d)
    counts_by_branch = {}
    max_eigenvalue = max_residual = max_orthogonality = 0.
    matrices = [np.eye(d), np.diag(np.arange(d, dtype=float)+1)]
    samples = cov[::51]
    traces = np.trace(samples, axis1=1, axis2=2)
    valid = traces > 1e-20
    matrices.extend(samples[valid] / traces[valid, None, None])
    for _ in range(64):
        x = rng.normal(size=(d, d))
        matrices.append(x @ x.T + .01*np.eye(d))
    for matrix in matrices:
        Arithmetic.counts.clear()
        vals, vectors = closed_eigh(matrix)
        c = dict(Arithmetic.counts)
        key = tuple(sorted(c.items()))
        counts_by_branch[key] = counts_by_branch.get(key, 0) + 1
        actual = np.linalg.eigvalsh(matrix)
        scale = np.linalg.norm(matrix)
        max_eigenvalue = max(max_eigenvalue, np.max(np.abs(actual-vals))/scale)
        max_residual = max(max_residual, np.linalg.norm(matrix@vectors-vectors*vals)/scale)
        max_orthogonality = max(max_orthogonality, np.linalg.norm(vectors.T@vectors-np.eye(d)))
    assert max_eigenvalue < 1e-6 and max_residual < 1e-6 and max_orthogonality < 1e-5
    rows = [{"operators": dict(key), "windows": value} for key, value in counts_by_branch.items()]
    arithmetic = ("add", "sub", "mul", "div", "neg", "sqrt")
    worst = max(sum(row["operators"].get(op, 0) for op in arithmetic) for row in rows)
    # Audited eigenpair kernel only. Costs beyond the basic/sqrt operations
    # are shown independently as a sensitivity interval, not Cortex timings.
    cycle_min = cycle_max = 0
    for row in rows:
        q = row["operators"]
        basic = sum(q.get(op, 0) * (14 if op in ("div", "sqrt") else 1) for op in arithmetic)
        trans = sum(q.get(op, 0) for op in ("acos", "cos"))
        cycle_min = max(cycle_min, basic+50*trans)
        cycle_max = max(cycle_max, basic+300*trans)
    return {"closed_form_eigen_flops": worst, "eigen_architecture_counts_by_path": rows,
            "eigen_flops_scope": "worst observed analytic eigenpair branch; add/sub/mul/div/neg/sqrt count as one, cos/acos reported separately",
            "closed_form_validation": {"matrices": len(matrices), "max_relative_eigenvalue_error": float(max_eigenvalue),
                                       "max_relative_eigenpair_residual": float(max_residual),
                                       "max_orthogonality_residual": float(max_orthogonality)},
            "m4f_eigen_estimate_ms_interval": [cycle_min/64000., cycle_max/64000.],
            "m4f_scope": "Analytic eigensolver operation model only, 1 cycle basic, 14 div/sqrt, 50–300 per libm trig call; excludes loads, branches, acquisition, filtering, covariance, gating, exp/log, and firmware.",
            "ram_bytes": 4*(2*WINDOW*d + 18*d*d + 20*d + 24),
            "ram_scope": "Illustrative float32 signal/high-frequency rings, 18 dense matrices, 20 vectors, 24 scalar states; excludes firmware, library stack and acquisition buffers."}


def main():
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    noise = load_noise()
    record = wfdb.rdrecord(str(INCART / "raw/I01"))
    results = {}
    for leads in LEADS:
        indexes = [record.sig_name.index(x) for x in leads]
        clean = np.ascontiguousarray(record.p_signal[:, indexes])
        x, _ = perturb(clean, standardized_noise(noise, 1, len(clean), indexes), 1, indexes, "outdoor_harsh")
        filt = np.ascontiguousarray(sosfilt(HP, x, axis=0))
        high = np.ascontiguousarray(sosfilt(HF, filt, axis=0))
        measure_airm(filt, high, STOP[:100])
        times = []
        for _ in range(5):
            begin = process_time_ns()
            filt = np.ascontiguousarray(sosfilt(HP, x, axis=0))
            high = np.ascontiguousarray(sosfilt(HF, filt, axis=0))
            checksum = measure_airm(filt, high, STOP)
            times.append((process_time_ns()-begin)/1e6/len(STOP))
            assert np.isfinite(checksum)
        cov, _, _ = collect_windows(filt, high, STOP)
        out = {"airm_ms_per_window": float(np.median(times)),
               "airm_cpu_repetitions_ms": times, "available_windows": len(STOP),
               "cpu_affinity": core, "process_max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "cpu_scope": "AIRM score and baseline, causal filters, covariance and Geo-SQI. Excludes JIT compilation and file IO."}
        try:
            out.update(arithmetic_audit(cov, len(leads)))
        except (AssertionError, ValueError, ZeroDivisionError) as error:
            out["analytic_eigen_audit_error"] = repr(error)
        results[f"{len(leads)} leads"] = out
    with (DIR / "efficiency.json").open("x") as file:
        file.write(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
