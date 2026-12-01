"""Check instantiated geodesic and paired bootstrap against independent references."""
import numpy as np
from sklearn.metrics import average_precision_score

from stats import ap_replicates, thresholds
from stream import geo_step

rng = np.random.default_rng(20261126)
errors = {}
for d in (3, 4):
    initial = rng.normal(size=(d, d+4))
    b = initial @ initial.T + np.eye(d)
    rotations, _ = np.linalg.qr(rng.normal(size=(d, d)))
    for name, transform in {
        "D": np.diag(np.linspace(.3, 3., d)),
        "W": rotations @ np.diag(np.linspace(.7, 1.4, d)),
    }.items():
        original, transformed = b.copy(), transform @ b @ transform.T
        previous_errors = []
        for _ in range(60):
            data = rng.normal(size=(d, d+4))
            c = data @ data.T + np.eye(d)
            score, original, _ = geo_step(c, original, True, False, np.empty(0))
            check, transformed, _ = geo_step(transform @ c @ transform.T, transformed, True, False, np.empty(0))
            previous_errors.append(abs(score-check))
        errors[f"{d}-{name}"] = max(previous_errors)
assert max(errors.values()) < 1e-10, errors
print({"actual_kernel_const_transform_max_error": errors}, flush=True)

y = np.r_[True, False, True, False, False, False, True, False, True]
score = np.array([.7, 0., .7, .4, .4, .2, .2, .5, .7])
group = np.repeat(np.arange(3), 3)
draws = np.array([[0, 3, 0], [2, 0, 1], [1, 1, 1], [3, 0, 0]], dtype=np.int16)
result = ap_replicates(y, score, group, draws)
ref = [average_precision_score(y, score)]
for row in draws:
    weights = row[group]
    ref.append(average_precision_score(y, score, sample_weight=weights) if (y @ weights) else np.nan)
np.testing.assert_allclose(result, ref, atol=1e-12, equal_nan=True)
t_f1, t90, t95 = thresholds(y, score)
for t, bound in [(t90, .90), (t95, .95)]:
    assert np.mean((score >= t)[y]) >= bound
    assert np.mean((score > t)[y]) < bound
print("Patient bootstrap AP, tied score cutoffs, and sensitivity tests passed.", flush=True)
