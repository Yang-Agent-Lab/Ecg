"""Data-free checks of the registered lead perturbation implementation."""
import json
import numpy as np
from perturbation_dev import matrices, reconstruct


def main():
    rng = np.random.default_rng(20261201)
    x = rng.normal(size=(32, 8, 1000))
    results = []
    for level in range(5):
        w = matrices(len(x), level, 20261201)
        assert np.array_equal(w, matrices(len(x), level, 20261201))
        assert np.max(np.linalg.cond(w)) < 20
        y = reconstruct(w @ x)
        assert np.isfinite(y).all() and y.shape == (32, 12, 1000)
        i, ii = y[:, 0], y[:, 1]
        errors = [np.max(np.abs(y[:, 2] - (ii - i))),
                  np.max(np.abs(y[:, 3] + (i + ii) / 2)),
                  np.max(np.abs(y[:, 4] - (i - ii / 2))),
                  np.max(np.abs(y[:, 5] - (ii - i / 2)))]
        assert max(errors) == 0
        results.append({'level': level, 'max_condition_number': float(np.max(np.linalg.cond(w))),
                        'max_reconstruction_error': float(max(errors))})
    print(json.dumps({'status': 'passed_data_free_only', 'levels': results}, indent=2))


if __name__ == '__main__':
    main()
