"""Frozen waveform engines, matched raw-geometry heads and compact fusion."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from inputs import AXIS, TASKS, axis, finite, fold, identity, read_fold

BASE, EUC, RIEM, FM, SHAM, MATCHED, AVG, SPEC, UNIFIED, GATE = ARMS = (
    "bigru_mt4_base", "bigru_mt4_3axis_euc_raw", "bigru_mt4_3axis_riem_raw",
    "fm_ft_mt4_only", "dual_no_riem_sham", "dual_euc_matched", "dual_riem_avg50",
    "dual_riem_task_stack_spec", "dual_riem_task_stack_unified", "dual_riem_geo_gate",
)
GATE_FEATURES = ("QRS_ST_AIRM_distance", "QRS_log_eigenratio_1_2", "QRS_log_eigenratio_2_3",
                 "QRS_eigen_entropy", "ST_eigen_entropy", "axis2_quality")


def clean_geometry(rows):
    with np.load(AXIS / "axis2_mats_cache.npz", allow_pickle=False) as z:
        identity(z["rows"], rows, "axis 2 rows")
        m, e, q = (z[f"clean_{name}"] for name in ("manifold", "euclidean", "sqi"))
    with np.load(AXIS / "axis1_3_cache.npz", allow_pickle=False) as z:
        identity(z["rows"], rows, "axis 1/3 rows")
        a_e, a_r, rr = (z[f"clean_{name}"] for name in ("euc40", "riem40", "rr12"))
    ext_e, ext_r = axis.intrinsic(m, e)
    raw_e = axis.offdiag(e)
    raw_r = axis.offdiag(axis.log_spd(m))
    n = len(rows)
    return {
        EUC: finite(np.c_[a_e, raw_e[:, 0], raw_e[:, 1], ext_e, rr], (n, 113), EUC),
        RIEM: finite(np.c_[a_r, raw_r[:, 0], raw_r[:, 1], ext_r, rr], (n, 113), RIEM),
        GATE: finite(np.c_[ext_r, q], (n, 6), GATE),
    }


def train_head(geo, frozen, fit, val, target, y, sources, seed):
    scaler = StandardScaler().fit(geo[fit])
    x = [np.c_[frozen["bigru_h"][ix], scaler.transform(geo[ix])] for ix in (fit, val, target)]
    z = frozen["bigru_z"]
    columns = []
    for j in range(4):
        columns.append(axis.fit_head(x[0], x[1], {"clean": x[2]}, z[fit, j], z[val, j],
                                     z[target, j], y[fit, j], y[val, j], sources, seed, "cpu", False))
    return (np.column_stack([c["val"] for c in columns]),
            np.column_stack([c["target"]["clean"] for c in columns])), columns


def safe_logit(p):
    return logit(np.clip(p, 1e-12, 1 - 1e-12))


def calibrated_stack(fm, secondary, labels):
    """Fit a single mixing weight and positive temperature per disease on non-target V."""
    x = tuple((safe_logit(a), safe_logit(b)) for a, b in zip(fm, secondary))
    weights, temps = [], []
    for j, y in enumerate(labels.T):
        design = np.column_stack([engine[:, j] for engine in x[0]])

        def objective(coefs):
            z = design @ coefs
            return (np.mean(np.logaddexp(0., z) - y * z),
                    design.T @ (expit(z) - y) / len(y))

        opt = minimize(objective, [0.5, 0.5], jac=True, method="SLSQP",
                       bounds=[(0, 10), (0, 10)], options={"ftol": 1e-12, "maxiter": 200},
                       constraints=[{"type": "ineq", "fun": lambda c: c.sum() - 0.1},
                                    {"type": "ineq", "fun": lambda c: 10.0 - c.sum()}])
        if not opt.success or not np.isfinite(opt.x).all() or not 0.1 - 1e-8 <= opt.x.sum() <= 10 + 1e-8:
            raise RuntimeError(f"Temperature/weight optimization failed for {TASKS[j]}: {opt.message}")
        temps.append(1.0 / opt.x.sum())
        weights.append(opt.x[1] / opt.x.sum())
    weight, temperature = np.asarray(weights), np.asarray(temps)
    probabilities = tuple(expit(((1 - weight) * a + weight * b) / temperature) for a, b in x)
    return probabilities, weight, temperature, x


def fit_gate(stack, geometry, y, groups, sources):
    """Learn a per-disease seven-input, no-intercept reliability adjustment.

    Specialized historical PVC logits exist only on V, so use a fixed
    group-wise split within non-target V for gate updates and early stopping.
    """
    stack_prob, baseline, temp, x = stack
    patient = np.char.add(np.char.add(sources, "::"), groups)
    fit, stop = next(GroupShuffleSplit(n_splits=1, test_size=.30, random_state=20261126)
                     .split(y, groups=patient))
    if np.intersect1d(patient[fit], patient[stop]).size:
        raise RuntimeError("Gate patient groups overlap")
    for subset in (fit, stop):
        if np.any(y[subset].sum(0) == 0) or np.any((1 - y[subset]).sum(0) == 0):
            raise RuntimeError("Gate V split lacks positive or negative labels")
    features = []
    for (a, b), q in zip(x, geometry):
        delta = (b - a)[..., None]
        features.append(np.concatenate([delta, np.repeat(q[:, None, :], 4, axis=1)], axis=-1))
    center = features[0][fit].mean(0)
    scale = np.maximum(features[0][fit].std(0), 1e-8)
    tensors = [torch.as_tensor((f - center) / scale, dtype=torch.float64) for f in features]
    engines = [tuple(torch.as_tensor(z, dtype=torch.float64) for z in pair) for pair in x]
    coefficients = torch.zeros((4, 7), dtype=torch.float64, requires_grad=True)
    labels = torch.as_tensor(y, dtype=torch.float64)
    baseline = torch.as_tensor(baseline, dtype=torch.float64)
    temp = torch.as_tensor(temp, dtype=torch.float64)
    optimizer = torch.optim.Adam([coefficients], lr=.01)

    def forward(ix, coefs):
        a, b = engines[ix]
        w = (baseline + torch.einsum("ndf,df->nd", tensors[ix], coefs)).clamp(0, 1)
        return ((1 - w) * a + w * b) / temp, w

    def evaluated(coefs):
        z = forward(0, coefs)[0].detach().numpy()
        return float(average_precision_score(y[stop], expit(z[stop]), average="macro"))

    identity(expit(forward(0, coefficients)[0].detach().numpy()), stack_prob[0], "gate epoch 0")
    best, best_epoch, best_c = evaluated(coefficients), 0, coefficients.detach().clone()
    for epoch in range(1, 101):
        optimizer.zero_grad()
        z = forward(0, coefficients)[0]
        loss = F.binary_cross_entropy_with_logits(z[fit], labels[fit]) + .01 * coefficients.square().mean()
        loss.backward()
        optimizer.step()
        score = evaluated(coefficients)
        if score > best:
            best, best_epoch, best_c = score, epoch, coefficients.detach().clone()
        if epoch - best_epoch >= 12:
            break
    gate_prob, gate_weights = [], []
    for ix in range(2):
        z, weights = forward(ix, best_c)
        gate_prob.append(expit(z.numpy()))
        gate_weights.append(weights.numpy())
    metadata = {"weight_bigru_at_zero": baseline.tolist(), "temperature": temp.tolist(),
                "best_epoch": best_epoch, "stop_macro_ap": best, "l2": .01,
                "coefficients": best_c.tolist(), "feature_center": center.tolist(),
                "feature_scale": scale.tolist(), "features": ["calibrated_logit_difference", *GATE_FEATURES],
                "gradient_v_records": len(fit), "early_stop_v_records": len(stop)}
    return tuple(gate_prob), tuple(gate_weights), metadata


def specialized(predictions, pvc):
    result = tuple(p.copy() for p in predictions)
    for table, col in zip(result, pvc):
        table[:, 0] = col
    return result


def run_fold(data, geo, seed, held):
    fit, val, target = fold(data, held)
    y, sources = data["y4"], data["source"]
    axis.validate_source_labels(y[fit], y[val], sources[val])
    frozen = read_fold(data, seed, held, load_embedding=True)
    p = {BASE: frozen["bigru"], FM: frozen["fm"]}
    meta = {BASE: {"temperature": frozen["bigru_temperature"].tolist()},
            FM: {"temperature": frozen["fm_temperature"].tolist()}}
    w = {BASE: np.ones(4), FM: np.zeros(4)}
    for name in (EUC, RIEM):
        p[name], columns = train_head(geo[name], frozen, fit, val, target, y, sources[val], seed)
        w[name] = np.ones(4)
        meta[name] = {key: [col[key] for col in columns]
                      for key in ("temperature", "best_epoch", "val_macro_ap")}
    riemann = specialized(p[RIEM], frozen["riem40_s20"])
    euclidean = specialized(p[EUC], frozen["euc40_s20"])
    p[AVG] = tuple((a + b) / 2 for a, b in zip(p[FM], riemann))
    w[AVG] = np.full(4, .5)
    meta[AVG] = {"pooling": "probability_average"}
    for name, right in ((SHAM, p[BASE]), (MATCHED, euclidean), (SPEC, riemann), (UNIFIED, p[RIEM])):
        stack = calibrated_stack(p[FM], right, y[val])
        p[name], w[name] = stack[:2]
        meta[name] = {"temperature": stack[2].tolist()}
        if name == SPEC:
            p[GATE], w[GATE], meta[GATE] = fit_gate(
                stack, (geo[GATE][val], geo[GATE][target]), y[val], data["groups"][val], sources[val])
    arrays = {}
    for name in ARMS:
        for j, ix in enumerate((val, target)):
            arrays[f"{name}__{j}"] = finite(p[name][j], (len(ix), 4), name)
            current = w[name][j] if name == GATE else np.broadcast_to(w[name], (len(ix), 4))
            if np.any((current < 0) | (current > 1)):
                raise ValueError(f"Invalid convex weights: {name}")
            arrays[f"{name}__w{j}"] = current
        meta[name]["target_mean_weight_bigru"] = arrays[f"{name}__w1"].mean(0).tolist()
        if name != GATE:
            meta[name]["weight_bigru"] = w[name].tolist()
    return arrays, meta
