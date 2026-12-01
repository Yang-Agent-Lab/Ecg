"""Frozen four-label T/V evaluation of three-axis geometry and BiGRU fusion."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler

BATCH = "20261125-riem-tta-3axis-4disease-6seed"
PREREG_SHA = "69242bd3e1d01e6933149286f3246dbafa7722596833edcf63a47af370ff7b39"
HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(101, 107))
DISEASES = ("PVC", "PAC", "AF", "RBBB")
CONDITIONS = ("clean", "gain", "global_mix", "local_mix")
A_ARMS = ("3Axis_Euc_Raw", "3Axis_Euc_Align", "3Axis_Riem_Raw",
          "3Axis_Riem_Recenter", "3Axis_Riem_SPDAlign")
B_ARMS = ("bigru_mt4_s1", "bigru_mt4_s2_global_only",
          "bigru_mt4_plus_3axis_euc_align", "bigru_mt4_plus_3axis_riem_spdalign")
TRI = np.triu_indices(8, k=1)
EYE = np.eye(8)


def sym(matrix):
    return (matrix + matrix.swapaxes(-1, -2)) / 2


def spectral(matrix, transform, positive=False):
    values, vectors = np.linalg.eigh(sym(matrix))
    if positive and np.any(values <= 0):
        raise ValueError("Expected positive-definite matrices")
    return sym((vectors * transform(values)[..., None, :]) @ vectors.swapaxes(-1, -2))


def log_spd(matrix):
    return spectral(matrix, np.log, positive=True)


def inv_sqrt(matrix):
    return spectral(matrix, lambda values: values ** -0.5, positive=True)


def weighted(matrix, quality):
    if not np.isfinite(quality).all() or np.any((quality < 0) | (quality > 1)):
        raise ValueError("Invalid SQI weights")
    if np.count_nonzero(quality) < 2:
        raise ValueError("Too few SQI-eligible records to align a domain")
    return np.average(matrix, axis=0, weights=quality)


def tangent_space(matrix, quality):
    """SQI-weighted AIRM mean, solved by congruence-equivariant updates."""
    good = quality > 0
    mean = weighted(matrix, quality)
    for _ in range(250):
        inverse = inv_sqrt(mean)
        tangents = log_spd(inverse @ matrix[good] @ inverse)
        delta = weighted(tangents, quality[good])
        if np.linalg.norm(delta) < 1e-11:
            return inverse, log_spd(inverse @ matrix @ inverse)
        root = spectral(mean, np.sqrt, positive=True)
        mean = sym(root @ spectral(delta, np.exp) @ root)
    raise ValueError("SQI-weighted Karcher mean did not converge")


def oriented_eigenbasis(tangents, quality):
    """Orient the eigenbasis of E[T²] with a spanning tree of odd moments."""
    values, basis = np.linalg.eigh(weighted(tangents @ tangents, quality))
    coordinates = basis.T @ tangents @ basis
    skew = weighted(coordinates ** 3, quality)
    # Prefer high-information edges. Each edge changes sign under a flip
    # of just one of its ends. The sign of the entire basis cancels in Q T Qᵀ.
    signs = np.zeros(len(basis))
    signs[-1] = 1
    for _ in range(len(signs) - 1):
        frontier = (signs != 0)[:, None] & (signs == 0)[None, :]
        i, j = np.unravel_index(np.argmax(np.where(frontier, np.abs(skew), -1)), skew.shape)
        signs[j] = signs[i] * (-1 if skew[i, j] < 0 else 1)
    return basis * signs, values


def tangent_rotation(source_t, target_t, source_sqi, target_sqi):
    source_basis, source_eigs = oriented_eigenbasis(source_t, source_sqi)
    target_basis, target_eigs = oriented_eigenbasis(target_t, target_sqi)
    return source_basis @ target_basis.T, source_eigs, target_eigs


def offdiag(matrix):
    return np.sqrt(2) * matrix[..., TRI[0], TRI[1]]


def synthetic_audit():
    rng = np.random.default_rng(122893)
    x = rng.normal(size=(128, 8, 8))
    symmetric = sym(x) * np.linspace(0.09, 0.29, 8)[None, :, None]
    source = spectral(sym(symmetric), np.exp)
    sqi = rng.uniform(0.1, 1, len(source))
    sqi[:15] = 0
    _, source_t = tangent_space(source, sqi)
    errors = []
    for condition in (3., 5., 10.):
        left, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        right, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        a = (left * np.geomspace(1, condition, 8)) @ right.T
        perm = rng.permutation(len(source))
        target = a @ source[perm] @ a.T
        _, target_t = tangent_space(target, sqi[perm])
        q, _, _ = tangent_rotation(source_t, target_t, sqi, sqi[perm])
        aligned = (q @ target_t @ q.T)[np.argsort(perm)]
        error = max(float(np.max(np.abs(aligned - source_t))),
                    float(np.max(np.abs(np.cov(offdiag(aligned).T) -
                                        np.cov(offdiag(source_t).T)))))
        orthogonality = float(np.max(np.abs(q.T @ q - EYE)))
        if not np.isfinite(aligned).all() or not error < 1e-10 or orthogonality >= 1e-12:
            raise RuntimeError(f"Synthetic GL(8) audit failed: {condition=}, {error=}, {orthogonality=}")
        errors.append(dict(condition=condition, max_error=error, orthogonality=orthogonality))
    return {"runs": errors, "target_labels_accessed": False}


def verify_prereg(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != PREREG_SHA:
        raise ValueError(f"Frozen preregistration hash mismatch: {digest}")


def write_json(path, payload):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def imports():
    """Resolve the existing frozen helper scripts by the basename of each run."""
    directories = sorted(
        p for p in Path(".scratch").glob("2026112[34]-*")
        if p.is_dir()
    )
    core = (Path("releases/d-mechanism-20261106-mechanism-r6")
            if Path("releases/d-mechanism-20261106-mechanism-r6/features.py").is_file()
            else Path("src"))
    dependencies = (core, Path(".scratch/ecg-pvc-fusion-permutation-audit-20261121"),
                    Path(".scratch"), *directories)
    sys.path[:0] = [str(p.resolve()) for p in dependencies]
    sys.dont_write_bytecode = True


def shrink_corr(windows):
    from phcm_and_dipole_crosscov_6seed_20261124 import corr_mats

    return 0.95 * corr_mats(windows) + 0.05 * EYE


def axis2(raw, valid):
    from beat_riemann_gated_dl_20261123 import SELECT
    from features import detect_r, highpass
    from phcm_and_dipole_crosscov_6seed_20261124 import karcher_mean, prepare_windows

    clean = highpass(raw, valid)[SELECT]
    peaks = detect_r(clean, valid) if valid > 30 else np.empty(0, dtype=int)
    qrs, stt, _, _ = prepare_windows(clean, peaks, valid)
    counts = np.array([len(qrs), len(stt)])
    wave = clean[:, :valid]
    full = shrink_corr((wave - wave.mean(axis=1, keepdims=True))[None, ...])
    windows = [shrink_corr(section) if len(section) else full for section in (qrs, stt)]
    manifold = np.stack([karcher_mean(section) for section in windows])
    euclidean = np.stack([section.mean(axis=0) for section in windows])
    unfiltered = raw[SELECT, :valid]
    centered = unfiltered - unfiltered.mean(axis=1, keepdims=True)
    baseline_ratio = np.linalg.norm(centered - wave) / max(np.linalg.norm(centered), 1e-12)
    condition = np.linalg.cond(manifold[0])
    quality = 0.
    if (counts.min() >= 4 and condition < 100 and np.isfinite(baseline_ratio)
            and baseline_ratio < 0.75 and np.isfinite(manifold).all()):
        quality = float(1 - baseline_ratio / 0.75)
    return manifold, euclidean, quality, counts


def mixing(rng, condition):
    left, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    right, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    return (left * np.geomspace(1, condition, 8)) @ right.T


def extraction_worker(task):
    from beat_riemann_gated_dl_20261123 import SELECT
    from riem_component_shrinkage_6seed_20261123 import extract_shrinkage_cache
    from riem_morph_rhythm_coupled_6seed_20261123 import extract_morph_rhythm_cache

    waves, masks, row_ids, sources, is_val, hospitals = task
    axis_1_3 = {}
    result = {}
    valid = masks.sum(axis=1).astype(int)
    if np.any(valid <= 0) or not np.array_equal(masks.astype(bool), np.arange(masks.shape[1]) < valid[:, None]):
        raise ValueError("Unexpected frozen valid-sample mask")
    for scenario in CONDITIONS:
        use = np.arange(len(waves)) if scenario == "clean" else np.flatnonzero(is_val)
        changed = waves[use].astype(np.float64)
        if scenario != "clean":
            for k, index in enumerate(use):
                rng = np.random.default_rng([71840, int(row_ids[index])])
                if scenario == "gain":
                    operator = np.diag(np.exp(rng.uniform(-1.1, 1.1, 8)))
                elif scenario == "global_mix":
                    operator = hospitals[sources[index]]
                else:
                    operator = mixing(rng, rng.uniform(1.01, 3.))
                n = valid[index]
                changed[k, SELECT, :n] = operator @ changed[k, SELECT, :n]
        records = [axis2(w, n) for w, n in zip(changed, valid[use])]
        if records:
            result[scenario] = tuple(np.stack(items) for items in zip(*records))
            # Clean cache was generated from the native frozen dtype.
            prior_waves = waves if scenario == "clean" else changed
            shrink = extract_shrinkage_cache(prior_waves, masks[use])[0]
            rhythm = extract_morph_rhythm_cache(prior_waves, masks[use])[0]
            axis_1_3[scenario] = (shrink["euc_full40_s20"], shrink["riem_full40_s20"],
                                  rhythm["rr_rhythm12_only"])
    return result, axis_1_3


def load_axes(data, workers):
    from multitask_confounder_highpass_stage1_6seed_20261124 import HELD_SOURCES, atomic_savez

    rng = np.random.default_rng(117023)
    hospitals = {held: mixing(rng, 3.) for held in HELD_SOURCES}
    is_val = data["role"] == "V"
    tasks = [(data["wave"][chunk], data["valid_mask"][chunk], data["rows"][chunk],
              data["source"][chunk], is_val[chunk], hospitals)
             for chunk in np.array_split(np.arange(len(is_val)), workers * 3)]
    by_condition = {cond: [] for cond in CONDITIONS}
    by_axis = {cond: [] for cond in CONDITIONS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result, axis_1_3 in pool.map(extraction_worker, tasks):
            for cond, records in result.items():
                by_condition[cond].append(records)
                by_axis[cond].append(axis_1_3[cond])
    axes = {cond: tuple(np.concatenate(pieces) for pieces in zip(*by_axis[cond]))
            for cond in CONDITIONS}
    root = Path(".scratch")
    with np.load(root / "20261123-riem-component-shrinkage-6seed/feat_cache_shrinkage.npz") as a1, \
         np.load(root / "20261123-riem-morph-rhythm-coupled-6seed/feat_cache_morph_rhythm.npz") as a3:
        frozen = (a1["euc_full40_s20"], a1["riem_full40_s20"], a3["rr_rhythm12_only"])
    for regenerated, cached in zip(axes["clean"], frozen):
        if not np.array_equal(regenerated, cached):
            raise RuntimeError(f"Frozen axis 1/3 cache did not reproduce: max error {np.max(np.abs(regenerated - cached))}")
    axes["clean"] = frozen
    matrices = {cond: tuple(np.concatenate(pieces) for pieces in zip(*by_condition[cond]))
                for cond in CONDITIONS}
    atomic_savez(HERE / "axis2_mats_cache.npz", rows=data["rows"],
                 stress_rows=data["rows"][is_val],
                 **{f"{cond}_{key}": value for cond, records in matrices.items()
                    for key, value in zip(("manifold", "euclidean", "sqi", "beat_counts"), records)})
    quality = {cond: {"eligible": int(np.count_nonzero(records[2])),
                      "records": len(records[2]),
                      "qrs_fallback": int(np.count_nonzero(records[3][:, 0] == 0)),
                      "stt_fallback": int(np.count_nonzero(records[3][:, 1] == 0))}
               for cond, records in matrices.items()}
    atomic_savez(HERE / "axis1_3_cache.npz", rows=data["rows"],
                 **{f"{cond}_{key}": value for cond, blocks in axes.items()
                    for key, value in zip(("euc40", "riem40", "rr12"), blocks)})
    write_json(HERE / "axis_receipt.json",
               {"quality": quality, "hospital_operators": {k: a.tolist() for k, a in hospitals.items()},
                "frozen_axis_1_3_max_abs_error": 0.})
    print("AXES_READY", quality, flush=True)
    return matrices, axes, quality, hospitals


def intrinsic(m, e):
    q, st = m[:, 0], m[:, 1]
    inv = inv_sqrt(q)
    dist = np.linalg.norm(log_spd(inv @ st @ inv), axis=(1, 2))
    r_values = np.linalg.eigvalsh(m)[..., ::-1]
    e_values = np.linalg.eigvalsh(e)[..., ::-1]
    p = r_values / r_values.sum(axis=-1, keepdims=True)
    ent = -(p * np.log(p)).sum(axis=-1)
    r_ratio = np.log(r_values[:, 0, :2] / r_values[:, 0, 1:3])
    e_ratio = e_values[:, 0, :2] / e_values[:, 0, 1:3]
    e_concentration = np.linalg.norm(e, axis=(2, 3)) / e_values.sum(axis=-1)
    e_distance = np.linalg.norm(e[:, 0] - e[:, 1], axis=(1, 2))
    return np.c_[e_distance, e_ratio, e_concentration], np.c_[dist, r_ratio, ent]


def euc_whiten(coords, quality):
    center = weighted(coords, quality)
    centered = coords - center
    cov = np.einsum("ni,n,nj->ij", centered, quality / quality.sum(), centered)
    values, vectors = np.linalg.eigh(sym(cov))
    scale = np.sqrt(np.maximum(values, max(values[-1], 1e-8) * 1e-5))
    local = (centered @ vectors) / scale
    sign = np.where(weighted(local ** 3, quality) < 0, -1, 1)
    return local * sign, (center, vectors, scale, sign)


def geometry(fit, source_rows, tgt_rows, matrices, axes, stress_idx):
    """Inputs contain only features, row masks and quality. Outcomes are unavailable."""
    clean_m, clean_e, clean_sqi, _ = matrices["clean"]
    q_source = clean_sqi[fit]
    s_raw_e = offdiag(clean_e[source_rows])
    s_raw_r = offdiag(log_spd(clean_m[source_rows]))
    s_intr_e, s_intr_r = intrinsic(clean_m[source_rows], clean_e[source_rows])
    source_t, source_ec = [], []
    for band in range(2):
        inv, _ = tangent_space(clean_m[fit, band], q_source)
        source_t.append(log_spd(inv @ clean_m[source_rows, band] @ inv))
        _, (center, vectors, scale, sign) = euc_whiten(offdiag(clean_e[fit, band]), q_source)
        source_ec.append(((s_raw_e[:, band] - center) @ vectors / scale) * sign)

    def assemble(main, ext, rr, coords):
        features = np.concatenate((main, *coords, ext, rr), axis=1)
        if features.shape[1] != 113 or not np.isfinite(features).all():
            raise RuntimeError("Invalid three-axis features")
        return features

    ae, ar, rr = (a[source_rows] for a in axes["clean"])
    src_e = assemble(ae, s_intr_e, rr, s_raw_e.transpose(1, 0, 2))
    src_r = assemble(ar, s_intr_r, rr, s_raw_r.transpose(1, 0, 2))
    src_ea = assemble(ae, s_intr_e, rr, source_ec)
    src_rec = assemble(ar, s_intr_r, rr, [offdiag(t) for t in source_t])
    train_val = dict(zip(A_ARMS, (src_e, src_ea, src_r, src_rec, src_rec)))
    target_features, diagnostics = {}, {}
    for cond in CONDITIONS:
        selection = tgt_rows if cond == "clean" else stress_idx
        m, e, quality, _ = (item[selection] for item in matrices[cond])
        qe, qr, rr = (item[selection] for item in axes[cond])
        ie, ir = intrinsic(m, e)
        raw_e = offdiag(e)
        rec, spd, euc, band_reports = [], [], [], []
        for band in range(2):
            _, tangent = tangent_space(m[:, band], quality)
            q, s_values, u_values = tangent_rotation(source_t[band][:len(fit)], tangent, q_source, quality)
            rec.append(offdiag(tangent))
            spd.append(offdiag(q @ tangent @ q.T))
            euc.append(euc_whiten(raw_e[:, band], quality)[0])
            s_moment = weighted(source_t[band][:len(fit)] @ source_t[band][:len(fit)], q_source)
            u_moment = weighted(tangent @ tangent, quality)
            band_reports.append({
                "orthogonality_max_error": float(np.max(np.abs(q.T @ q - EYE))),
                "source_eigenvalues": s_values.tolist(), "target_eigenvalues": u_values.tolist(),
                "sqrt_moment_gap_before": float(np.linalg.norm(spectral(s_moment, np.sqrt) -
                                                               spectral(u_moment, np.sqrt))),
                "sqrt_moment_gap_after": float(np.linalg.norm(spectral(s_moment, np.sqrt) -
                                                              q @ spectral(u_moment, np.sqrt) @ q.T)),
            })
        target_features[cond] = dict(zip(A_ARMS, (
            assemble(qe, ie, rr, raw_e.transpose(1, 0, 2)),
            assemble(qe, ie, rr, euc),
            assemble(qr, ir, rr, offdiag(log_spd(m)).transpose(1, 0, 2)),
            assemble(qr, ir, rr, rec),
            assemble(qr, ir, rr, spd),
        )))
        diagnostics[cond] = {"source_eligible": int(np.count_nonzero(q_source)),
                             "target_eligible": int(np.count_nonzero(quality)),
                             "target_total": len(quality), "bands": band_reports}
    return train_val, target_features, diagnostics


def frozen_inputs():
    from multitask_confounder_highpass_stage1_6seed_20261124 import HELD_SOURCES, load_tv_data_with_4tasks

    data = load_tv_data_with_4tasks(Path("."))
    if (len(data["rows"]) != 7112 or np.count_nonzero(data["role"] == "V") != 1764
            or set(data["source"]) != set(HELD_SOURCES) or set(data["role"]) != {"T", "V"}
            or data["y4"].shape != (7112, 4) or not np.all(data["m4"] == 1)
            or not np.isin(data["y4"], [0, 1]).all()):
        raise ValueError("Unexpected frozen T/V inputs")
    return data


def read_axes(data):
    with np.load(HERE / "axis2_mats_cache.npz") as cache:
        if (not np.array_equal(cache["rows"], data["rows"])
                or not np.array_equal(cache["stress_rows"], data["rows"][data["role"] == "V"])):
            raise ValueError("Axis 2 cache row mismatch")
        matrices = {cond: tuple(cache[f"{cond}_{key}"]
                                for key in ("manifold", "euclidean", "sqi", "beat_counts"))
                    for cond in CONDITIONS}
    with np.load(HERE / "axis1_3_cache.npz") as cache:
        if not np.array_equal(cache["rows"], data["rows"]):
            raise ValueError("Axis 1/3 cache row mismatch")
        axes = {cond: tuple(cache[f"{cond}_{key}"] for key in ("euc40", "riem40", "rr12"))
                for cond in CONDITIONS}
    return matrices, axes, json.loads((HERE / "axis_receipt.json").read_text())


def temperature(logits, labels):
    def nll(log_t):
        z = logits / np.exp(log_t)
        return np.mean(np.logaddexp(0., z) - labels * z)
    result = minimize_scalar(nll, bounds=(np.log(0.1), np.log(10.)), method="bounded")
    if not result.success:
        raise RuntimeError("Non-target V temperature optimization failed")
    return float(np.exp(result.x))


def val_threshold(labels, probabilities):
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    scores = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
    best = np.flatnonzero(scores[:-1] == scores[:-1].max())[-1]
    return float(thresholds[best])


def validate_source_labels(y_fit, y_val, val_sites):
    if np.any(y_fit.sum(axis=0) == 0) or np.any((1 - y_fit).sum(axis=0) == 0):
        raise ValueError("Source T lacks a disease class")
    for site in np.unique(val_sites):
        y = y_val[val_sites == site]
        if np.any(y.sum(axis=0) == 0) or np.any((1 - y).sum(axis=0) == 0):
            raise ValueError(f"Non-target V source {site} lacks a disease class")


def proba_record(val_logits, stress_logits, y_val, details):
    temp = temperature(val_logits, y_val)
    return {"val": expit(val_logits / temp),
            "target": {cond: expit(z / temp) for cond, z in stress_logits.items()},
            "temperature": temp, **details}


def linear_arm(task):
    from multitask_confounder_highpass_stage1_6seed_20261124 import C_GRID, macro_val_ap

    arm, x, target, y_fit, y_val, v_sites = task
    n = len(y_fit)
    sites = np.unique(v_sites)
    scaler = StandardScaler().fit(x[:n])
    x_train, x_val = scaler.transform(x[:n]), scaler.transform(x[n:])
    target_std = {cond: scaler.transform(f) for cond, f in target.items()}
    result = []
    for j in range(len(DISEASES)):
        best_score = -1.
        for c in C_GRID:
            fit = LogisticRegression(C=c, solver="lbfgs", max_iter=1200).fit(x_train, y_fit[:, j])
            z = fit.decision_function(x_val)
            score = macro_val_ap(y_val[:, j], v_sites, sites, z)
            if score > best_score:
                best_score, best_c, best, best_z = score, c, fit, z
        result.append(proba_record(best_z, {k: best.decision_function(v) for k, v in target_std.items()},
                                   y_val[:, j], {"C": best_c, "val_macro_ap": best_score}))
    return arm, result


@contextmanager
def stage2_device(force_cpu):
    """Claim a free eligible physical GPU or keep CUDA hidden for CPU."""
    def discover():
        common = ["nvidia-smi"]
        listing = subprocess.check_output(
            common + ["--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
        jobs = subprocess.check_output(
            common + ["--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True)
        occupied = {line.strip() for line in jobs.splitlines() if line.strip()}
        if any(not item.startswith(("GPU-", "MIG-")) for item in occupied):
            raise ValueError("Unrecognized GPU occupancy output")
        return {idx: uuid for idx, uuid in
                (tuple(part.strip() for part in line.split(",")) for line in listing.splitlines())
                if idx in {"1", "2", "3"} and uuid not in occupied}

    if not force_cpu:
        try:
            available = discover()
        except (OSError, subprocess.SubprocessError, ValueError):
            available = {}
        for index, uuid in sorted(available.items()):
            try:
                lock = Path(f"/tmp/ecg_gpu_claim_{index}.lock").open("a")
            except OSError:
                continue
            with lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    still_free = discover().get(index) == uuid
                except (OSError, subprocess.SubprocessError, ValueError):
                    continue
                if still_free:
                    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
                    try:
                        yield "cuda:0", {"kind": "cuda", "physical_gpu": int(index), "uuid": uuid}
                    finally:
                        os.environ["CUDA_VISIBLE_DEVICES"] = ""
                    return
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    yield "cpu", {"kind": "cpu", "reason": "forced_cpu" if force_cpu else "no_claimable_gpu_1_2_3"}


def fit_head(x_fit, x_val, x_targets, z_fit, z_val, z_tgt, y_fit, y_val,
             val_sources, seed, device, smoke):
    import torch
    import torch.nn.functional as F
    from multitask_confounder_highpass_stage1_6seed_20261124 import macro_val_ap
    from riem_component_shrinkage_6seed_20261123 import SingleConcatHead

    random.seed(seed + 40000)
    torch.manual_seed(seed + 40000)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    opts = {"device": device, "dtype": torch.float32}
    x_train = torch.as_tensor(x_fit, **opts)
    x_valid = torch.as_tensor(x_val, **opts)
    x_test = {k: torch.as_tensor(v, **opts) for k, v in x_targets.items()}
    base_train, base_valid, base_test, train_labels = (
        torch.as_tensor(v, **opts) for v in (z_fit, z_val, z_tgt, y_fit))
    head = SingleConcatHead(x_fit.shape[1]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    rng = np.random.default_rng(seed + 700)
    sites = np.unique(val_sources)

    def evaluate(z, x):
        head.eval()
        with torch.inference_mode():
            return head(z, x).cpu().numpy().astype(np.float64)

    best_ep, best_z = 0, evaluate(base_valid, x_valid)
    best = macro_val_ap(y_val, val_sources, sites, best_z)
    state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    for epoch in range(1, (3 if smoke else 60) + 1):
        head.train()
        batches = np.array_split(rng.permutation(len(x_train)), math.ceil(len(x_train) / 64))
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(head(base_train[batch], x_train[batch]),
                                                      train_labels[batch])
            loss.backward()
            optimizer.step()
        logits = evaluate(base_valid, x_valid)
        score = macro_val_ap(y_val, val_sources, sites, logits)
        if score > best:
            best, best_ep, best_z = score, epoch, logits
            state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        if not smoke and epoch >= 5 and epoch - best_ep >= 10:
            break
    head.load_state_dict(state)
    stress = {cond: evaluate(base_test, x) for cond, x in x_test.items()}
    return proba_record(best_z, stress, y_val, {"best_epoch": best_ep, "val_macro_ap": best})


def deep_fold(task):
    root, seed, held, fit, val, target, y_fit, y_val, sites, geo, shifted, device, smoke = task
    filename = f"hp_aug_mt4_s1__seed{seed}__{held}.npz"
    with np.load(root / filename, allow_pickle=False) as cache:
        if not np.array_equal(cache["val_idx"], val) or not np.array_equal(cache["tgt_idx"], target):
            raise ValueError(f"Frozen BiGRU fold identity mismatch: {filename}")
        z, h = cache["z_all"], cache["h_all"]
    if z.shape != (7112, 4) or h.shape != (7112, 256) or not np.isfinite(z).all() or not np.isfinite(h).all():
        raise ValueError(f"Unexpected frozen BiGRU feature values: {filename}")
    n = len(fit)
    inputs = []
    for geo_arm in (None, A_ARMS[1], A_ARMS[-1]):
        x, clean, mixed = h[np.r_[fit, val]], h[target], h[target]
        if geo_arm is not None:
            scaler = StandardScaler().fit(geo[geo_arm][:n])
            x = np.c_[x, scaler.transform(geo[geo_arm])]
            clean = np.c_[clean, scaler.transform(shifted["clean"][geo_arm])]
            mixed = np.c_[mixed, scaler.transform(shifted["global_mix"][geo_arm])]
        inputs.append((x, {"clean": clean, "global_mix": mixed}))
    report = {arm: [] for arm in B_ARMS}
    for j in range(len(DISEASES)):
        clean_target = z[target, j].astype(np.float64)
        report[B_ARMS[0]].append(proba_record(z[val, j].astype(np.float64),
                                             dict.fromkeys(("clean", "global_mix"), clean_target),
                                             y_val[:, j], {"best_epoch": 0}))
        chosen = np.arange(n)
        if smoke:
            chosen = np.sort(np.r_[np.flatnonzero(y_fit[:, j] == 1)[:16],
                                  np.flatnonzero(y_fit[:, j] == 0)[:112]])
        for arm, (x, stress) in zip(B_ARMS[1:], inputs):
            report[arm].append(fit_head(x[chosen], x[n:], stress, z[fit[chosen], j], z[val, j],
                                        clean_target, y_fit[chosen, j], y_val[:, j], sites,
                                        seed, device, smoke))
    if not smoke:
        print(f"PART_B_FOLD_READY {held} seed={seed}", flush=True)
    return seed, held, report


def determinism(task):
    smoke = (*task[:-1], True)
    first = deep_fold(smoke)[2]
    second = deep_fold(smoke)[2]
    error = 0.
    for arm in B_ARMS:
        for left, right in zip(first[arm], second[arm]):
            error = max(error, float(np.max(np.abs(left["val"] - right["val"]))))
            for cond in ("clean", "global_mix"):
                error = max(error, float(np.max(np.abs(left["target"][cond] - right["target"][cond]))))
            if left["best_epoch"] != right["best_epoch"] or left["temperature"] != right["temperature"]:
                raise RuntimeError("Stage 2 seed repeat changed early stopping or temperature")
    print(f"DETERMINISM_MAX_ABS_ERROR {error:.3e}", flush=True)
    if error != 0.:
        raise RuntimeError("Stage 2 determinism smoke failed")
    return error


def metrics(y, p, decision, allow_no_positives=False):
    positive = int(y.sum())
    if not positive and not allow_no_positives:
        raise ValueError("Target evaluation set has no positives for a disease")
    tp = int(np.sum(decision & (y == 1)))
    denom = positive + int(decision.sum())
    return {"ap": float(average_precision_score(y, p)) if positive else None,
            "f1": 2 * tp / denom if denom else None,
            "recall": tp / positive if positive else None}


def summary_stats(diff, reference, boot):
    valid = boot[np.isfinite(boot)]
    if not len(valid):
        raise ValueError("All paired bootstrap replicates are undefined")
    lo, hi = np.quantile(valid, (0.025, 0.975))
    tail = min(np.count_nonzero(valid <= 0), np.count_nonzero(valid >= 0))
    return {"delta": float(diff), "delta_pp": float(100 * diff),
            "relative_pct": float(100 * diff / reference) if reference else None,
            "ci95": [float(lo), float(hi)],
            "p_two_sided": min(1., 2 * (tail + 1) / (len(valid) + 1)),
            "bootstrap_valid": len(valid)}


def bootstrap_scores(y, p, decisions, inv, draws, threshold_metrics):
    from dual_stream_beat_riemann_dl_20261123 import vectorized_ap_bootstrap

    result = {"ap": vectorized_ap_bootstrap(y, p, inv, draws)}
    if threshold_metrics:
        ng = draws.shape[1]
        count = lambda sel: draws @ np.bincount(inv[sel], minlength=ng).astype(np.float64)
        positives = count(y == 1)
        true_positives = count(decisions & (y == 1))
        denominators = positives + count(decisions)
        result["recall"] = np.divide(true_positives, positives, out=np.full(len(draws), np.nan),
                                     where=positives > 0)
        result["f1"] = np.divide(2 * true_positives, denominators, out=np.full(len(draws), np.nan),
                                 where=denominators > 0)
    return result


def evaluate_part(part, scores, data, folds):
    # Scores are fully frozen before held-out labels enter this function.
    is_val = data["role"] == "V"
    target_rows = np.flatnonzero(is_val)
    loc = np.full(len(is_val), -1, dtype=int)
    loc[target_rows] = np.arange(is_val.sum())
    y = data["y4"][target_rows].astype(int)
    sites = data["site"][target_rows]
    src = data["source"][target_rows]
    groups = np.char.add(np.char.add(src.astype(str), "::"), data["groups"][target_rows].astype(str))
    arms = A_ARMS if part == "A" else B_ARMS
    seeds = (0,) if part == "A" else SEEDS
    conditions = CONDITIONS if part == "A" else ("clean", "global_mix")
    cohorts = {"pooled_3main": sites != "cpsc_supplemental", "all_dev_v": np.ones(len(y), bool),
               **{str(site): sites == site for site in np.unique(sites)}}
    predictions, classifications = {}, {}
    fold_meta = {}
    for arm in arms:
        for condition in conditions:
            key = (condition, arm)
            predictions[key] = np.full((len(seeds), len(y), 4), np.nan)
            classifications[key] = np.zeros((len(seeds), len(y), 4), dtype=bool)
        for held, (_, val, target) in folds.items():
            for j, disease in enumerate(DISEASES):
                records = [scores[seed, held][arm][j] for seed in seeds]
                y_val = data["y4"][val, j].astype(int)
                thresholds = [val_threshold(y_val, record["val"]) for record in records]
                ens_threshold = val_threshold(y_val, np.mean([rec["val"] for rec in records], axis=0))
                fold_meta.setdefault(arm, {}).setdefault(held, {})[disease] = {
                    "ensemble_threshold": ens_threshold,
                    "runs": {str(seed): {"threshold": threshold, **{k: v for k, v in record.items()
                                                                  if k not in {"val", "target"}}}
                             for seed, threshold, record in zip(seeds, thresholds, records)},
                }
                for cond in conditions:
                    k = (cond, arm)
                    for index, (record, thresh) in enumerate(zip(records, thresholds)):
                        predictions[k][index, loc[target], j] = record["target"][cond]
                        classifications[k][index, loc[target], j] = record["target"][cond] >= thresh

    primary = cohorts["pooled_3main"]
    _, inv = np.unique(groups[primary], return_inverse=True)
    n_groups = int(inv.max()) + 1
    rng = np.random.default_rng(488001)
    draws = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=10_000).astype(np.int16)
    table = {cond: {} for cond in conditions}
    boot = {}
    for key, p in predictions.items():
        cond, arm = key
        if not np.isfinite(p).all():
            raise ValueError(f"Incomplete held-out predictions for {key}")
        avg = p.mean(axis=0)
        dec = np.zeros(avg.shape, bool)
        for held, (_, _, target) in folds.items():
            threshold = [fold_meta[arm][held][d]["ensemble_threshold"] for d in DISEASES]
            dec[loc[target]] = avg[loc[target]] >= threshold
        result = {}
        for cohort, selected in cohorts.items():
            cols = [metrics(y[selected, j], avg[selected, j], dec[selected, j], cohort != "pooled_3main")
                    for j in range(4)]
            result[cohort] = dict(zip(DISEASES, cols))
            result[cohort]["macro_ap"] = (float(np.mean([m["ap"] for m in cols]))
                                           if all(m["ap"] is not None for m in cols) else None)
            result[cohort]["records"] = int(selected.sum())
            result[cohort]["groups"] = int(len(np.unique(groups[selected])))
            result[cohort]["positives"] = dict(zip(DISEASES, y[selected].sum(axis=0).tolist()))
        if part == "B":
            result["per_seed_pooled_3main"] = {}
            for i, seed in enumerate(seeds):
                cols = [metrics(y[primary, j], p[i, primary, j], classifications[key][i, primary, j])
                        for j in range(4)]
                result["per_seed_pooled_3main"][str(seed)] = {
                    **dict(zip(DISEASES, cols)), "macro_ap": float(np.mean([m["ap"] for m in cols])),
                }
        table[cond][arm] = result
        distributions = [bootstrap_scores(y[primary, j], avg[primary, j], dec[primary, j],
                                           inv, draws, part == "B") for j in range(4)]
        boot[key] = {**dict(zip(DISEASES, distributions)),
                     "macro_ap": np.mean([item["ap"] for item in distributions], axis=0)}

    if part == "A":
        pairs = [(A_ARMS[-1], A_ARMS[1]), (A_ARMS[-1], A_ARMS[2]), (A_ARMS[3], A_ARMS[1])]
    else:
        pairs = [(B_ARMS[-1], baseline) for baseline in B_ARMS[:-1]]
    comparisons = {}

    def comparison(k1, k0):
        left, right = [table[c][a]["pooled_3main"] for c, a in (k1, k0)]
        b1, b0 = boot[k1], boot[k0]
        out = {}
        for d in DISEASES:
            out[d] = {metric: summary_stats(left[d][metric] - right[d][metric], right[d][metric],
                                            distribution - b0[d][metric])
                      for metric, distribution in b1[d].items()}
        out["macro_ap"] = summary_stats(left["macro_ap"] - right["macro_ap"], right["macro_ap"],
                                        b1["macro_ap"] - b0["macro_ap"])
        if part == "B":
            per1, per0 = [table[c][a]["per_seed_pooled_3main"] for c, a in (k1, k0)]
            deltas = [per1[str(seed)]["macro_ap"] - per0[str(seed)]["macro_ap"] for seed in seeds]
            out["macro_ap"]["positive_seeds"] = int(np.count_nonzero(np.array(deltas) > 0))
            out["macro_ap"]["per_seed_delta"] = dict(zip(map(str, seeds), deltas))
        return out

    for cond in conditions:
        comparisons[cond] = {f"{a} vs {b}": comparison((cond, a), (cond, b)) for a, b in pairs}
    stability = {cond: {a: comparison((cond, a), ("clean", a)) for a in arms}
                 for cond in conditions if cond != "clean"}
    return {"tables": table, "pairwise_pooled_3main": comparisons,
            "stress_change_from_clean_pooled_3main": stability, "fold_selection": fold_meta,
            "bootstrap_groups_pooled_3main": n_groups, "bootstrap_resamples": len(draws)}


def run_batch(args, audit):
    import platform
    import scipy
    import sklearn
    import torch
    from multitask_confounder_highpass_stage1_6seed_20261124 import HELD_SOURCES

    data = frozen_inputs()
    if not all((HERE / name).is_file() for name in ("axis2_mats_cache.npz", "axis1_3_cache.npz", "axis_receipt.json")):
        load_axes(data, args.workers)
    matrices, axes, receipt = read_axes(data)
    source, role, labels = data["source"], data["role"], data["y4"]
    val_pos = np.full(len(role), -1, dtype=int)
    val_pos[role == "V"] = np.arange(np.count_nonzero(role == "V"))
    folds, fold_diagnostics = {}, {}
    a_tasks, b_tasks = [], []
    frozen_stage1 = Path(".scratch/20261124-multitask-confounder-highpass-stage1-6seed/frozen_bigru")
    for held in HELD_SOURCES:
        fit = np.flatnonzero((source != held) & (role == "T"))
        val = np.flatnonzero((source != held) & (role == "V"))
        target = np.flatnonzero((source == held) & (role == "V"))
        if np.intersect1d(np.r_[fit, val], target).size:
            raise RuntimeError("Fold target leakage")
        geo, shifted, diag = geometry(fit, np.r_[fit, val], target, matrices, axes, val_pos[target])
        folds[held] = (fit, val, target)
        fold_diagnostics[held] = diag
        y_fit, y_val, v_sites = labels[fit], labels[val], source[val]
        validate_source_labels(y_fit, y_val, v_sites)
        a_tasks.extend((held, (arm, geo[arm], {cond: shifted[cond][arm] for cond in CONDITIONS},
                               y_fit, y_val, v_sites)) for arm in A_ARMS)
        b_tasks.extend((frozen_stage1, s, held, fit, val, target, y_fit, y_val, v_sites,
                        geo, shifted) for s in SEEDS)
        print(f"FOLD_GEOMETRY_READY {held} fit={len(fit)} val={len(val)} target={len(target)}", flush=True)

    with ProcessPoolExecutor(max_workers=1) as pool:
        repeat_error = pool.submit(determinism, (*b_tasks[0], "cpu", False)).result()
    audit["stage2_determinism_max_error"] = repeat_error
    write_json(HERE / "audit.json", audit)

    a_scores = {(0, held): {} for held in HELD_SOURCES}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        a_futures = [(held, pool.submit(linear_arm, task)) for held, task in a_tasks]
        for held, future in a_futures:
            arm, result = future.result()
            a_scores[0, held][arm] = result
    part_a = evaluate_part("A", a_scores, data, folds)
    write_json(HERE / "part_a.json", part_a)
    print("PART_A_DONE", flush=True)

    with stage2_device(args.cpu) as (device, device_receipt):
        deep_tasks = [(*task, device, False) for task in b_tasks]
        print(f"PART_B_DEVICE {device_receipt}", flush=True)
        if device != "cpu":
            audit["stage2_cuda_determinism_max_error"] = determinism(deep_tasks[0])
            write_json(HERE / "audit.json", audit)
        if device == "cpu":
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                deep_results = list(pool.map(deep_fold, deep_tasks))
        else:
            deep_results = [deep_fold(task) for task in deep_tasks]
    b_scores = {(seed, held): predictions for seed, held, predictions in deep_results}
    part_b = evaluate_part("B", b_scores, data, folds)
    write_json(HERE / "part_b.json", part_b)
    print("PART_B_DONE", flush=True)

    write_json(HERE / "summary.json", {
        "batch": BATCH, "preregistration_sha256": PREREG_SHA,
        "diseases": DISEASES, "seeds": SEEDS,
        "boundary": {"data": "frozen T/V", "records": len(role),
                     "validation_records": int(np.count_nonzero(role == "V")),
                     "alignment_target_labels_accessed": False,
                     "locked_test_payload_accessed": False,
                     "target_evaluation": "transductive feature-only alignment over held-source V",
                     "group_units": "frozen patient/group IDs; CPSC frozen restored-file SHA groups"},
        "method": {"axis2_coordinates": "28 strict upper-triangle entries, sqrt(2) weighting",
                   "part_b_stress": "frozen clean BiGRU logits and features, perturbed geometry only",
                   "calibration": "source V binary NLL, one scalar per disease / fold / model",
                   "threshold": "source V maximizes F1; ties choose highest threshold",
                   "test_artifact": "paired cluster percentile bootstrap and two-sided sign-tail p"},
        "axis_audit": receipt, "alignment_diagnostics": fold_diagnostics,
        "audit": audit, "stage2_device": device_receipt,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "sklearn": sklearn.__version__, "torch": str(torch.__version__)},
        "part_a": part_a, "part_b": part_b, "status": "ALL_DONE_EXIT_0",
    })
    print("ALL_DONE_EXIT_0", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--axes-only", action="store_true")
    parser.add_argument("--prereg", type=Path, default=HERE / f"{BATCH}.md")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    verify_prereg(args.prereg)
    audit = synthetic_audit()
    print("SYNTHETIC_AUDIT_OK", json.dumps(audit), flush=True)
    if not args.audit_only:
        imports()
        if args.axes_only:
            load_axes(frozen_inputs(), args.workers)
        else:
            run_batch(args, audit)


if __name__ == "__main__":
    main()
