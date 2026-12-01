"""Frozen T/V and INCART evaluation for batch 20261124-phcm-and-dipole-crosscov-6seed."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import math
import os
from pathlib import Path
import subprocess

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from scipy.spatial.distance import cdist
import torch

import airm_record_targeted_cov_6seed_20261124 as prior
from beat_riemann_gated_dl_20261123 import frozen

CORR = ("corr40_euc_low", "corr40_le_low", "corr40_phcm_sym", "corr40_lsm")
LOWRANK = (
    "lowrank_euc_crosscov", "lowrank_airm_no_pt", "lowrank_airm_qrs_only",
    "lowrank_airm_stt_shuffle", "lowrank_airm_crosscov_r3",
    "lowrank_airm_crosscov_r4", "gl8_tpca_airm_r3",
)
ARMS = ("stage1_base", "stage2_global_only", "corr40_le", *CORR, *LOWRANK)
DIMS = dict.fromkeys(CORR, 40) | dict.fromkeys(LOWRANK, 46)
DIMS["lowrank_airm_qrs_only"] = 34
SHRINKAGE = ".scratch/20261123-riem-component-shrinkage-6seed"
RESNET = ".scratch/20261123-resnet1d-cross-backbone-6seed"
SOURCE = Path(__file__).resolve()


def verify_tv_inputs(root, source, split_name, split_sha):
    """Verify frozen source/provenance and map only inputs consumed by T/V loader.

    The legacy verifier hashes full combined waveform and label arrays.
    Do not hash or scan combined arrays, whose payload includes locked rows.
    """
    data = root / frozen.DATA_ROOT_REL
    split_path = root / frozen.SPLIT_ROOT_REL / split_name
    if frozen.sha256(split_path) != split_sha:
        raise ValueError("Frozen split digest mismatch")
    split = json.loads(split_path.read_text())
    if split["source"] != source or not all(
        split["verification"].get(key) is True
        for key in ("no_group_leak", "covers_source", "disjoint_rows")
    ):
        raise ValueError("Invalid frozen split")
    for name in ("records.csv", "provenance.json"):
        if frozen.sha256(data / name) != frozen.SOURCE_METADATA_SHA[name]:
            raise ValueError(f"Metadata digest mismatch: {name}")
    tv = [split["splits"][role] for role in ("T", "V")]
    train, valid = (set(part["row_indices"]) for part in tv)
    assert len(train) == split["counts"]["T"]["records"]
    assert len(valid) == split["counts"]["V"]["records"]
    assert train and valid and not train & valid
    assert not set(tv[0]["group_keys"]) & set(tv[1]["group_keys"])
    arrays = [
        np.load(data / name, mmap_mode="r", allow_pickle=False)
        for name in ("signals.npy", "valid_samples.npy", "labels.npy", "masks.npy")
    ]
    assert arrays[0].shape[1:] == (12, 1000) and arrays[1].shape[1:] == (1000,)
    assert arrays[2].shape[1:] == arrays[3].shape[1:] == (4,)
    return data, split_path, train, valid, *arrays, None, None, None


def load_data(root):
    import csv

    # Assert source membership before allowing the reused loader to index arrays.
    with (root / frozen.DATA_ROOT_REL / "records.csv").open() as handle:
        source_by_row = [r["source"] for r in csv.DictReader(handle)]

    def verify(root, source, split_name, split_sha):
        result = verify_tv_inputs(root, source, split_name, split_sha)
        assert all(source_by_row[i] == source for i in result[2] | result[3])
        return result

    original = frozen.verify_inputs
    frozen.verify_inputs = verify
    try:
        data = prior.load_tv_data(root)
    finally:
        frozen.verify_inputs = original
    assert len(data["rows"]) == 7112 and np.count_nonzero(data["role"] == "V") == 1764
    return data


def spectral(matrix, operation, positive=False):
    eigenvalues, vectors = np.linalg.eigh(prior.sym(matrix))
    if positive and np.any(eigenvalues <= 0):
        raise ValueError("Expected positive definite matrix")
    return prior.sym((vectors * operation(eigenvalues)[..., None, :]) @ np.swapaxes(vectors, -1, -2))


def log_spd(matrix):
    return spectral(matrix, np.log, positive=True)


def inv_sqrt(matrix):
    return spectral(matrix, lambda eigenvalues: eigenvalues ** -0.5, positive=True)


def karcher_mean(matrices):
    # Reuse the arithmetic initialization and AIRM updates of the prior mean.
    # The previous generic eig-function floors negative tangent eigenvalues
    # before exp. Exponentiating a tangent must preserve its negative spectrum.
    mean = matrices.mean(axis=0)
    for _ in range(12):
        root = spectral(mean, np.sqrt, positive=True)
        inverse = inv_sqrt(mean)
        delta = log_spd(inverse @ matrices @ inverse).mean(axis=0)
        mean = prior.sym(root @ spectral(delta, np.exp) @ root)
        if np.linalg.norm(delta) < 1e-7:
            break
    return mean


def log_scaled(corr):
    """Newton solve in log-diagonal coordinates using the Fréchet derivative."""
    n = corr.shape[-1]
    log_diag = np.zeros(corr.shape[:-1])
    for _ in range(8):
        d = np.exp(log_diag)
        matrix = corr * d[..., :, None] * d[..., None, :]
        w, u = np.linalg.eigh(matrix)
        assert (w > 0).all()
        log_w = np.log(w)
        result = (u * log_w[..., None, :]) @ u.swapaxes(-1, -2)
        error = result.sum(axis=-1)
        active = np.max(np.abs(error), axis=-1) > 5e-14
        if not active.any():
            break
        wa, ua, la = w[active], u[active], log_w[active]
        dw = wa[..., :, None] - wa[..., None, :]
        dl = la[..., :, None] - la[..., None, :]
        frechet = 2 / (wa[..., :, None] + wa[..., None, :])
        np.divide(dl, dw, out=frechet, where=np.abs(dw) > 1e-8 * frechet ** -1)
        diagonal_basis = ua[:, :, :, None] * ua[:, :, None, :]
        transformed = frechet * (wa[..., :, None] + wa[..., None, :])
        jacobian = np.einsum("bpi,bij,bkij,bj->bpk", ua, transformed, diagonal_basis, ua.sum(axis=1))
        correction = np.linalg.solve(jacobian, error[active, :, None])[..., 0]
        log_diag[active] -= correction
    d = np.exp(log_diag)
    result = log_spd(corr * d[..., :, None] * d[..., None, :])
    return result, float(np.max(np.abs(result.sum(axis=-1))))


def leave_one_out(values):
    return (values.sum(axis=0) - values) / (len(values) - 1)


def ball_distance(a, b):
    a_gap = 1 - np.sum(a * a, axis=-1)
    b_gap = 1 - np.sum(b * b, axis=-1)
    return 2 * np.arcsinh(np.linalg.norm(a - b, axis=-1) / np.sqrt(a_gap * b_gap))


def phcm_distances(corr):
    m = len(corr)
    all_distances = np.zeros((m, m))
    all_ref = np.zeros(m)
    all_rows = np.zeros((m, m, 8))
    for shift in (0, 2, 4, 6):
        perm = np.roll(np.arange(8), shift)
        chol = np.linalg.cholesky(corr[:, perm][:, :, perm])
        rows = np.zeros_like(all_rows)
        refs = np.zeros((m, 7))
        for i in range(1, 8):
            y = chol[:, i, :i] / (1 + chol[:, i, i, None])
            square = np.sum(y * y, axis=-1, keepdims=True)
            klein = 2 * y / (1 + square)
            gamma = (1 + square) / (1 - square)
            center = leave_one_out(gamma * klein) / leave_one_out(gamma)
            center = center / (1 + np.sqrt(1 - np.sum(center * center, axis=-1, keepdims=True)))
            refs[:, i - 1] = ball_distance(y, center)
            rows[..., perm[i]] = ball_distance(y[:, None], y[None, :])
        all_rows += rows
        all_ref += np.linalg.norm(refs, axis=-1)
        all_distances += np.linalg.norm(rows, axis=-1)
    return all_distances / 4, all_ref / 4, all_rows / 4


def corr_distances(corr, name):
    if name == "corr40_phcm_sym":
        return phcm_distances(corr), 0.0
    if name == "corr40_lsm":
        matrix, error = log_scaled(corr)
    else:
        matrix = log_spd(corr) if name == "corr40_le_low" else corr
        error = 0.0
    rows = np.linalg.norm(matrix[:, None] - matrix[None], axis=-1)
    ref = np.linalg.norm(matrix - leave_one_out(matrix), axis=(-2, -1))
    return (np.linalg.norm(rows, axis=-1), ref, rows), error


def off_diagonal(values):
    m = len(values)
    return values[~np.eye(m, dtype=bool)].reshape(m, m - 1, *values.shape[2:])


def beat_deviation(distances, ref):
    median = np.log1p(np.median(off_diagonal(distances), axis=1))
    return np.column_stack((median, np.log1p(ref), median - np.median(median)))


def corr_summary(qrs, stt, name):
    (dist, ref, rows), error = corr_distances(qrs, name)
    beat = np.column_stack((beat_deviation(dist, ref), np.log1p(np.median(off_diagonal(rows), axis=1))))
    dist16, _ = prior.summarize_dist_block(dist, ref)
    cluster = dist16[6:]
    stt4 = np.zeros(4)
    if len(stt) >= 3:
        (s_dist, s_ref, _), stt_error = corr_distances(stt, name)
        s_beat = beat_deviation(s_dist, s_ref)
        q25, q90 = np.percentile(off_diagonal(s_dist), (25, 90))
        stt4 = [s_beat[:, 0].mean(), s_beat[:, 0].max(), s_beat[:, 2].max(),
                np.log1p(q90) - np.log1p(q25)]
        error = max(error, stt_error)
    return np.r_[beat.mean(axis=0), beat.max(axis=0), cluster, stt4], error


def corr_mats(windows):
    norm = np.linalg.norm(windows, axis=-1, keepdims=True)
    unit = np.divide(windows, norm, out=np.zeros_like(windows), where=norm > 0)
    return prior.sym(unit @ unit.swapaxes(-1, -2))


def shrink_correlations(corr):
    return 0.97 * corr + 0.03 * np.eye(8)


def covariance(windows):
    return prior.sym(windows @ windows.swapaxes(-1, -2) / windows.shape[-1])


def energy(values):
    """Same four summaries as the template, in normalized coordinates."""
    lead = np.sqrt(np.mean(values ** 2, axis=-1))
    rel = np.log(lead / np.median(lead, axis=0))
    global_rms = np.sqrt(np.mean(values ** 2, axis=(1, 2)))
    rel_global = np.log(global_rms / np.median(global_rms))
    deviation = np.linalg.norm(rel, axis=-1)
    return np.array([np.max(np.abs(rel_global)), rel_global.std(), deviation.max(),
                     np.log1p(deviation.max() / (np.median(deviation) + 0.1))])


def transport_coordinates(qrs, stt):
    mu = karcher_mean(qrs)
    nu = karcher_mean(stt)
    inv_mu = inv_sqrt(mu)
    inv_nu = inv_sqrt(nu)
    q = log_spd(inv_mu @ qrs @ inv_mu)
    s = log_spd(inv_nu @ stt @ inv_nu)
    orthogonal = whitened_transport(inv_mu, nu)
    return q, *move_tangents(s, orthogonal)


def whitened_transport(inv_destination, source):
    # The orthogonal polar factor of invsqrt(mu) sqrt(nu) equals
    # invsqrt(invsqrt(mu) nu invsqrt(mu)) invsqrt(mu) sqrt(nu).
    left, _, right = np.linalg.svd(inv_destination @ spectral(source, np.sqrt, positive=True))
    return left @ right


def move_tangents(s, orthogonal):
    moved = prior.sym(orthogonal @ s @ orthogonal.T)
    source_flat = s.reshape(len(s), -1)
    moved_flat = moved.reshape(len(s), -1)
    error = float(np.max(np.abs(source_flat @ source_flat.T - moved_flat @ moved_flat.T)))
    return moved, error


def coupling(q, s):
    """12 invariant descriptors using Frobenius-isometric symmetric vectorization."""
    if len(q) < 3:
        return np.zeros(12), np.zeros((len(q), 4))
    q = q.reshape(len(q), -1)
    s = s.reshape(len(s), -1)
    q = q - q.mean(axis=0)
    s = s - s.mean(axis=0)
    dot = np.einsum("ij,ij->i", q, s)
    qn, sn = np.linalg.norm(q, axis=1), np.linalg.norm(s, axis=1)
    magnitude = qn * sn
    cosine = np.divide(dot, magnitude, out=np.zeros_like(dot), where=magnitude > 1e-12)
    cov = q.T @ s / len(q)
    sv = np.linalg.svd(cov, compute_uv=False)
    odd = np.linalg.norm(cov - cov.T)
    peak = int(np.argmax(qn))
    strength = np.abs(dot)
    snr = strength[peak] / (np.median(strength) + 0.1)
    rho = dot.sum() / max(float(np.linalg.norm(qn) * np.linalg.norm(sn)), 1e-12)
    stats = [rho, dot.mean(), *sv[:3], sv.sum(), odd, cosine[peak], magnitude[peak],
             snr, dot[peak], strength.std()]
    return np.asarray(stats), np.column_stack((cosine, magnitude, dot, qn))


def airm_deviation(matrices, euclidean=False, summarize=True):
    if euclidean:
        centered = matrices - leave_one_out(matrices)
        flat = matrices.reshape(len(matrices), -1)
        distances = cdist(flat, flat)
    else:
        white = inv_sqrt(matrices)
        relative = white[:, None] @ matrices[None] @ white[:, None]
        distances = np.linalg.norm(np.log(np.linalg.eigvalsh(prior.sym(relative))), axis=-1)
        means = np.stack([karcher_mean(np.delete(matrices, i, axis=0))
                          for i in range(len(matrices))])
        inv_means = inv_sqrt(means)
        centered = log_spd(inv_means @ matrices @ inv_means)
    ref = np.linalg.norm(centered, axis=(-1, -2))
    eigen = np.linalg.eigvalsh(centered)
    spec = np.column_stack((eigen.sum(axis=1), eigen[:, -1], eigen[:, 0],
                            eigen[:, -1] - eigen[:, 0]))
    stats = np.empty(0)
    if summarize:
        dist16, _ = prior.summarize_dist_block(distances, ref)
        stats = np.r_[dist16, spec.mean(axis=0), spec.max(axis=0)]
    return stats, np.column_stack((beat_deviation(distances, ref), spec))


def dipole(qr, sr, rank):
    basis = np.linalg.eigh(qr.mean(axis=0))[1][:, -rank:]
    q = prior.sym(basis.T @ qr @ basis) + 0.001 * np.eye(rank)
    s = prior.sym(basis.T @ sr @ basis) + 0.001 * np.eye(rank)
    escape = 1 - np.trace(q - 0.001 * np.eye(rank), axis1=-1, axis2=-2) / np.trace(qr, axis1=-1, axis2=-2)
    local = np.linalg.eigh(qr)[1][..., -rank:]
    # Principal-angle sine via the orthogonal residual avoids arccos near 1.
    residual = local - basis @ (basis.T @ local)
    sine = np.linalg.svd(residual, compute_uv=False)
    angles = np.arcsin(np.clip(sine, 0, 1))
    return q, s, np.column_stack((escape, np.linalg.norm(angles, axis=-1), angles[:, 0]))


def tangent_pca(qrs, stt):
    """Align separately whitened tangents by full-space PT before projection."""
    joined = np.concatenate((qrs.transpose(1, 0, 2).reshape(8, -1),
                             stt.transpose(1, 0, 2).reshape(8, -1)), axis=1)
    u, sigma, _ = np.linalg.svd(joined, full_matrices=False)
    if sigma[-1] <= 1e-10 * sigma[0]:
        return None
    conditioned = u.T / sigma[:, None]
    qw, sw = conditioned @ qrs, conditioned @ stt
    qc, deg_q, *_ = prior.build_record_targeted_covs(qw, 0.05)
    sc, deg_s, *_ = prior.build_record_targeted_covs(sw, 0.05)
    if deg_q or deg_s:
        return None
    # Use all valid QRS for the shared basis. The paired subset determines coupling.
    mu = karcher_mean(qc)
    mi = inv_sqrt(mu)
    qt = log_spd(mi @ qc @ mi)
    nu = karcher_mean(sc)
    ni = inv_sqrt(nu)
    st = log_spd(ni @ sc @ ni)
    st, transport_error = move_tangents(st, whitened_transport(mi, nu))
    basis = np.linalg.eigh(np.mean(qt @ qt, axis=0))[1][:, -3:]
    q_small = prior.sym(basis.T @ qt @ basis)
    s_small = prior.sym(basis.T @ st @ basis)
    q = spectral(q_small, np.exp)
    s = spectral(s_small, np.exp)
    total = np.linalg.norm(qt, axis=(-1, -2))
    kept = basis @ q_small @ basis.T
    lost = np.linalg.norm(qt - kept, axis=(-1, -2))
    eigen = np.linalg.eigvalsh(qt)
    sub = np.column_stack((lost / np.maximum(total, 1e-12), total, np.linalg.norm(eigen[:, :5], axis=-1)))
    # Orthogonal-invariant relative energy in full QRS-whitened coordinates.
    trace = np.trace(covariance(mi @ qw), axis1=-1, axis2=-2)
    relative = 0.5 * np.log(trace / np.median(trace))
    energy4 = np.array([np.abs(relative).max(), relative.std(), np.abs(relative).mean(),
                        np.log1p(np.abs(relative).max() / (np.median(np.abs(relative)) + 0.1))])
    return q, s, sub, energy4, transport_error


def windows(wave, centers, valid, start, stop):
    idx = np.flatnonzero((centers >= -start) & (centers <= valid - stop))
    samples = wave[:, centers[idx, None] + np.arange(start, stop)].transpose(1, 0, 2)
    centered = samples - samples.mean(axis=-1, keepdims=True)
    good = np.all(np.linalg.norm(centered, axis=-1) > 0, axis=-1)
    return centered[good], idx[good]


def record_features(qrs, stt, pair, beat_level=False):
    audit = dict(lsm=0.0, transport=0.0, conditions=[], fallback_pair_count=int(len(pair) < 3),
                 fallback_qrs_count=int(len(qrs) < 3), fallback_gl_count=0)
    if len(qrs) < 3:
        return {name: np.zeros(dim) for name, dim in DIMS.items()}, audit
    qr, sr = corr_mats(qrs), corr_mats(stt)
    q_corr, s_corr = shrink_correlations(qr), shrink_correlations(sr)
    out = {}
    qnorm = np.sqrt(np.mean(qrs ** 2, axis=(0, 2), keepdims=True))
    energy4 = energy(qrs / qnorm)
    corr_names = (CORR[0], CORR[2], CORR[3]) if beat_level else CORR
    for name in corr_names:
        if beat_level:
            (dist, ref, _), error = corr_distances(q_corr, name)
            out[name] = beat_deviation(dist, ref)
        else:
            stats, error = corr_summary(q_corr, s_corr, name)
            out[name] = np.r_[stats, energy4]
        audit["lsm"] = max(audit["lsm"], error)

    def fill(name, q, s, sub, energy_block, control="pt", shared=None):
        euclidean = control == "euclidean"
        if shared is None:
            shared = airm_deviation(q, euclidean, summarize=not beat_level)
        stats, beat = shared
        c = np.zeros(12)
        c_beat = np.zeros((len(q), 4))
        if len(pair) >= 3 and control != "qrs_only":
            qp = q[pair]
            if euclidean:
                v, w = qp, s
            elif control == "no_pt":
                v, w = log_spd(qp), log_spd(s)
            else:
                v, w, error = transport_coordinates(qp, s)
                audit["transport"] = max(audit["transport"], error)
            if control == "shuffle":
                w = np.roll(w, 1, axis=0)
            c, c_beat[pair] = coupling(v, w)
        if beat_level:
            out[name] = np.column_stack((beat, sub, c_beat))
        else:
            if control == "qrs_only":
                c = np.empty(0)
            out[name] = np.r_[stats, sub.mean(axis=0), sub.max(axis=0), c, energy_block]
        return shared

    q, s, sub = dipole(qr, sr, 3)
    ev = np.linalg.eigvalsh(q)
    audit["conditions"] = (ev[:, -1] / ev[:, 0]).tolist()
    shared = fill(LOWRANK[4], q, s, sub, energy4)
    fill(LOWRANK[0], q, s, sub, energy4, "euclidean")
    if not beat_level:
        fill(LOWRANK[1], q, s, sub, energy4, "no_pt", shared)
        fill(LOWRANK[2], q, s, sub, energy4, "qrs_only", shared)
        fill(LOWRANK[3], q, s, sub, energy4, "shuffle", shared)
        q4, s4, sub4 = dipole(qr, sr, 4)
        fill(LOWRANK[5], q4, s4, sub4, energy4)
    gl = tangent_pca(qrs, stt) if len(pair) >= 3 else None
    if gl is None:
        audit["fallback_gl_count"] = 1
        out[LOWRANK[6]] = np.zeros((len(qrs), 14) if beat_level else 46)
    else:
        *values, error = gl
        audit["transport"] = max(audit["transport"], error)
        fill(LOWRANK[6], *values)
    for name, value in out.items():
        assert np.isfinite(value).all(), name
        if not beat_level:
            assert value.shape == (DIMS[name],), (name, value.shape)
    return out, audit


def prepare_windows(wave, peaks, valid, max_beats=None):
    qrs, q_idx = windows(wave, peaks, valid, -10, 15)
    if max_beats and len(qrs) > max_beats:
        keep = np.linspace(0, len(qrs) - 1, max_beats).round().astype(int)
        qrs, q_idx = qrs[keep], q_idx[keep]
    stt, s_idx = windows(wave, peaks[q_idx], valid, 15, 45)
    return qrs, stt, s_idx, q_idx


def short_worker(task):
    wave, valid, gain, affine = task
    valid = max(min(int(valid), 1000), 30)
    wave = prior.highpass(wave, valid)[prior.SELECT]
    peaks = prior.detect_r(wave, valid)
    wave = wave.astype(np.float64)
    qrs, stt, pair, _ = prepare_windows(wave, peaks, valid, prior.MAX_BEATS)
    clean, audit = record_features(qrs, stt, pair)
    if gain is None:
        return clean, None, None, audit
    # The perturbation acts on the same independently detected beat windows.
    g, g_audit = record_features(gain @ qrs, gain @ stt, pair)
    a, a_audit = record_features(affine @ qrs, affine @ stt, pair)
    audit["lsm"] = max(audit["lsm"], g_audit["lsm"], a_audit["lsm"])
    audit["transport"] = max(audit["transport"], g_audit["transport"], a_audit["transport"])
    audit["perturbed_gl_fallback"] = [g_audit["fallback_gl_count"], a_audit["fallback_gl_count"]]
    return clean, g, a, audit


def audit_batch(records, perturbed):
    conditions = [v for record in records for v in record[3]["conditions"]]
    drift = {}
    for name in DIMS:
        clean, gain, affine = (np.stack([r[i][name] for r in perturbed]) for i in range(3))
        drift[name] = {
            f"{key}_{metric}": float(value)
            for key, features in (("gain", gain), ("affine", affine))
            for metric, value in (("max_abs", np.max(np.abs(features - clean))),
                                  ("rel_l2", np.linalg.norm(features - clean) / max(np.linalg.norm(clean), 1e-12)))
        }
    return dict(n_records=len(records), n_perturbed=len(perturbed), nonfinite_count=0,
                lsm_max_row_sum=max(r[3]["lsm"] for r in records),
                transport_max_inner_product_error=max(r[3]["transport"] for r in records),
                rank3_median_condition=float(np.median(conditions)),
                rank3_n_conditions=len(conditions),
                drift=drift,
                **{key: sum(r[3][key] for r in records) for key in
                   ("fallback_pair_count", "fallback_qrs_count", "fallback_gl_count")},
                fallback_gl_perturbed=np.sum([r[3]["perturbed_gl_fallback"]
                                              for r in perturbed], axis=0).tolist())


def enforce_math(audit):
    assert audit["lsm_max_row_sum"] < 1e-9, audit["lsm_max_row_sum"]
    assert audit["transport_max_inner_product_error"] < 1e-12, audit["transport_max_inner_product_error"]
    assert audit["rank3_median_condition"] < 200, audit["rank3_median_condition"]
    for name in (CORR[2], CORR[3], LOWRANK[4], LOWRANK[5]):
        assert audit["drift"][name]["gain_max_abs"] < 1e-10, (name, audit["drift"][name])
    assert audit["drift"][LOWRANK[6]]["affine_max_abs"] < 1e-8, audit["drift"][LOWRANK[6]]


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def precompute(root, output, data, workers, smoke):
    gain = np.stack(prior.sample_perturbations(len(data["y"]), "gain", 20261124))
    affine = np.stack(prior.sample_perturbations(len(data["y"]), "affine", 20261125))
    valid = data["valid_mask"].sum(axis=1)
    v = data["role"] == "V"
    selected = np.arange(len(v))
    if smoke:
        selected = np.sort(np.random.default_rng(20261124).choice(selected, 32, replace=False))
    tasks = ((data["wave"][i], valid[i], gain[i] if smoke or v[i] else None,
              affine[i] if smoke or v[i] else None) for i in selected)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        extracted = []
        for result in pool.map(short_worker, tasks, chunksize=8):
            extracted.append(result)
            if len(extracted) % 500 == 0:
                print(f"FEATURES_DONE {len(extracted)}/{len(selected)}", flush=True)
    perturbed = [entry for entry in extracted if entry[1] is not None]
    audit = audit_batch(extracted, perturbed)
    audit["script_sha256"] = prior.sha256_file(SOURCE)
    audit["smoke_rows"] = data["rows"][selected].tolist() if smoke else None
    if smoke:
        sample_mask = v & np.isin(np.arange(len(v)), selected)
        assert sample_mask.any()
        for perturbation in (gain, affine):
            baseline = prior.compute_corr40_perturbed(
                data["wave"][sample_mask], data["valid_mask"][sample_mask], perturbation[sample_mask])
            assert baseline.shape == (int(sample_mask.sum()), 40) and np.isfinite(baseline).all()
        audit["baseline_perturbation_smoke_n"] = int(sample_mask.sum())
    write_json(output / ("smoke.json" if smoke else "feature_audit.json"), audit)
    print(f"FEATURE_AUDIT {json.dumps(audit)}", flush=True)
    enforce_math(audit)
    if smoke:
        return
    shrink_path = root / SHRINKAGE / "feat_cache_shrinkage.npz"
    with np.load(shrink_path, allow_pickle=False) as source:
        baseline = source["riem_full40_s20"]
    assert baseline.shape == (7112, 40) and np.isfinite(baseline).all()
    cache = {"rows": data["rows"], "val_rows": data["rows"][v],
             "script_sha256": np.array(prior.sha256_file(SOURCE)), "clean__corr40_le": baseline,
             "gain__corr40_le": prior.compute_corr40_perturbed(data["wave"][v], data["valid_mask"][v], gain[v]),
             "affine__corr40_le": prior.compute_corr40_perturbed(data["wave"][v], data["valid_mask"][v], affine[v])}
    for name in DIMS:
        cache["clean__" + name] = np.stack([r[0][name] for r in extracted])
        cache["gain__" + name] = np.stack([r[1][name] for r in perturbed])
        cache["affine__" + name] = np.stack([r[2][name] for r in perturbed])
    np.savez_compressed(output / "features.tmp.npz", **cache)
    (output / "features.tmp.npz").replace(output / "features.npz")
    print("FEATURE_CACHE_DONE", flush=True)


INCART_ARMS = {
    "RR_rel": None,
    "RR_rel+corr_euc_low": CORR[0],
    "RR_rel+phcm_sym": CORR[2],
    "RR_rel+lsm": CORR[3],
    "RR_rel+lowrank_airm_r3": LOWRANK[4],
    "RR_rel+lowrank_euc_r3": LOWRANK[0],
    "RR_rel+gl8_tpca_r3": LOWRANK[6],
}


def incart_record(task):
    import wfdb
    from scipy.signal import resample_poly
    from dprobe_mechanism import align_annotations
    from incart_within_window_riemann_20261123 import LEADS

    raw_dir, name, patient = task
    record = wfdb.rdrecord(str(raw_dir / name))
    ann = wfdb.rdann(str(raw_dir / name), "atr")
    positions = [list(map(str.upper, record.sig_name)).index(lead.upper()) for lead in LEADS]
    assert record.fs == 257
    symbols = np.asarray(ann.symbol)
    output = []
    audit = np.zeros(3, dtype=int)
    for start in range(0, record.sig_len - 2569, 2570):
        block = resample_poly(record.p_signal[start:start + 2570, positions].T, 100, 257, axis=1)
        mask = (ann.sample >= start) & (ann.sample < start + 2570)
        centers = np.rint((ann.sample[mask] - start) * 100 / 257).astype(int)
        peaks, labels = align_annotations(block, centers, symbols[mask], refine=True)
        if len(peaks) < 3:
            continue
        wave = prior.highpass(block, block.shape[1])[prior.SELECT].astype(np.float64)
        qrs, stt, pair, peak_index = prepare_windows(wave, peaks, block.shape[1])
        median_rr = np.median(np.diff(peaks)) / 100
        use = np.isin(labels[peak_index], ("N", "V")) & (peak_index > 0) & (peak_index < len(peaks) - 1)
        if len(qrs) < 3 or not use.any() or median_rr <= 0:
            continue
        x, qa = record_features(qrs, stt, pair, beat_level=True)
        audit += [1, qa["fallback_pair_count"], qa["fallback_gl_count"]]
        index = peak_index[use]
        prev = (peaks[index] - peaks[index - 1]) / 100
        next_ = (peaks[index + 1] - peaks[index]) / 100
        rr = np.column_stack((prev, next_, prev / median_rr, next_ / median_rr, prev / next_))
        output.append((rr, (labels[index] == "V").astype(int), *(x[key][use] for key in list(INCART_ARMS.values())[1:])))
    if not output:
        return patient, None, audit
    return patient, tuple(np.concatenate(column) for column in zip(*output)), audit


def incart_suite(root, output, workers):
    from dprobe_incart import official_mapping
    from incart_within_window_riemann_20261123 import ap_bootstrap
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler

    raw = root / "execution/d-mechanism-20261106-v1/incart-raw-20261106-v1/raw"
    mapping = official_mapping(raw / "files-patients-diagnoses.txt")
    assert len(mapping) == 75 and len(set(mapping.values())) == 32
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = []
        for item in pool.map(incart_record, [(raw, name, mapping[name]) for name in sorted(mapping)]):
            records.append(item)
            if len(records) % 10 == 0 or len(records) == 75:
                print(f"INCART_EXTRACTED {len(records)}/75", flush=True)
    parts = [(p, cols) for p, cols, _ in records if cols is not None]
    rr, y, *blocks = (np.concatenate(c) for c in zip(*(columns for _, columns in parts)))
    patients = np.concatenate([np.repeat(p, len(c[1])) for p, c in parts])
    _, group, counts = np.unique(patients, return_inverse=True, return_counts=True)
    assert len(counts) == 32
    weights = 1 / counts[group]
    prediction = np.full((len(y), len(INCART_ARMS)), np.nan)
    fold_ids = np.full(len(y), -1)
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    all_features = [rr] + [np.column_stack((rr, block)) for block in blocks]

    def metrics(indices, column):
        score = prediction[indices, column]
        return {"ap": float(average_precision_score(y[indices], score, sample_weight=weights[indices])),
                "auroc": float(roc_auc_score(y[indices], score, sample_weight=weights[indices]))}

    for fold, (fit, test) in enumerate(split.split(rr, y, patients), 1):
        assert not np.intersect1d(patients[fit], patients[test]).size
        assert np.all(fold_ids[test] == -1)
        fold_ids[test] = fold
        w_fit = weights[fit] / weights[fit].mean()
        for column, x in enumerate(all_features):
            scaler = StandardScaler().fit(x[fit], sample_weight=w_fit)
            model = LogisticRegression(C=1, max_iter=1500)
            model.fit(scaler.transform(x[fit]), y[fit], sample_weight=w_fit)
            prediction[test, column] = model.predict_proba(scaler.transform(x[test]))[:, 1]
        folds.append(dict(fold=fold, n_patients=len(np.unique(patients[test])),
                          n_beats=len(test), n_positive=int(y[test].sum()),
                          arms={name: metrics(test, j) for j, name in enumerate(INCART_ARMS)}))
        print(f"INCART_FOLD_DONE {fold}/5", flush=True)
    assert np.isfinite(prediction).all() and np.all(fold_ids > 0)
    clean = {name: metrics(np.arange(len(y)), j) for j, name in enumerate(INCART_ARMS)}
    summary = dict(n_records=len(records), n_beats=len(y), n_patients=len(counts),
                   n_positive=int(y.sum()), folds=folds, clean=clean)
    summary.update(zip(("n_windows", "fallback_pair_count", "fallback_gl_count"),
                       np.sum([item[2] for item in records], axis=0).tolist()))
    write_json(output / "incart.json", summary)
    np.savez_compressed(output / "incart_oof.npz", y=y, group=group, fold=fold_ids,
                        probabilities=prediction, arms=list(INCART_ARMS))
    draws = np.random.default_rng(42).multinomial(32, np.full(32, 1 / 32), size=10000)
    boot = {name: ap_bootstrap(y, prediction[:, j], group, counts, draws)
            for j, name in enumerate(INCART_ARMS)}
    pairs = [(name, "RR_rel") for name in list(INCART_ARMS)[1:]]
    pairs += [("RR_rel+phcm_sym", "RR_rel+corr_euc_low"),
              ("RR_rel+lsm", "RR_rel+corr_euc_low"),
              ("RR_rel+lowrank_airm_r3", "RR_rel+lowrank_euc_r3"),
              ("RR_rel+gl8_tpca_r3", "RR_rel+lowrank_euc_r3")]
    summary["contrasts"] = {}
    for candidate, control in pairs:
        delta = boot[candidate] - boot[control]
        delta = delta[np.isfinite(delta)]
        p = min(1.0, 2 * (min(np.count_nonzero(delta <= 0), np.count_nonzero(delta >= 0)) + 1) / (len(delta) + 1))
        summary["contrasts"][f"{candidate} - {control}"] = dict(
            delta_ap=clean[candidate]["ap"] - clean[control]["ap"],
            ci95=np.percentile(delta, [2.5, 97.5]).tolist(), p_two_sided=p)
    write_json(output / "incart.json", summary)
    print("INCART_DONE", flush=True)
    return summary


def ensure_idle_gpu():
    configured = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"], text=True)
    running = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True).splitlines()
    inventory = [row.split(", ") for row in rows.splitlines()]
    match = [row for row in inventory if row[0] in ("1", "2", "3") and configured in row[:2]]
    if len(match) != 1:
        raise RuntimeError("Select exactly one physical GPU from 1, 2, 3")
    index, uuid, used = match[0]
    if int(used) >= 100 or uuid in running:
        raise RuntimeError(f"GPU {index} is occupied ({used} MiB)")
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    print(f"GPU_IDLE_CHECK index={index} memory_used_mib={used} compute_apps=0", flush=True)


def train(root, output, data):
    ensure_idle_gpu()
    v = data["role"] == "V"
    with np.load(output / "features.npz", allow_pickle=False) as cache:
        assert np.array_equal(cache["rows"], data["rows"])
        assert np.array_equal(cache["val_rows"], data["rows"][v])
        assert str(cache["script_sha256"]) == prior.sha256_file(SOURCE)
        names = ARMS[2:]
        clean = {name: cache[f"clean__{name}"] for name in names}
        gain = {name: np.zeros_like(clean[name]) for name in names}
        affine = {name: np.zeros_like(clean[name]) for name in names}
        for name in names:
            gain[name][v] = cache[f"gain__{name}"]
            affine[name][v] = cache[f"affine__{name}"]
    summary = dict(batch_id="20261124-phcm-and-dipole-crosscov-6seed",
                   script_sha256=prior.sha256_file(SOURCE),
                   features_sha256=prior.sha256_file(output / "features.npz"),
                   smoke=json.loads((output / "smoke.json").read_text()),
                   features=json.loads((output / "feature_audit.json").read_text()),
                   incart=json.loads((output / "incart.json").read_text()), backbones={})
    assert summary["smoke"]["script_sha256"] == summary["script_sha256"]
    enforce_math(summary["smoke"])
    assert len(summary["incart"]["folds"]) == 5 and "contrasts" in summary["incart"]
    pairs = [(name, control) for name in names for control in ARMS[:3] if name != control]
    pairs += [(name, CORR[0]) for name in CORR[1:]]
    pairs += [(name, control) for name in LOWRANK[-3:] for control in LOWRANK[:4]]
    device = torch.device("cuda")
    seed, held = 101, "PTB-XL"
    fit = np.flatnonzero((data["source"] != held) & (data["role"] == "T"))
    val = np.flatnonzero((data["source"] != held) & v)
    target = np.flatnonzero((data["source"] == held) & v)
    for name, folder, prefix in (
        ("inception1d", root / SHRINKAGE / "formal/frozen_s1", "s1"),
        ("resnet1d", root / RESNET / "formal/frozen_s1_resnet", "s1_resnet"),
    ):
        for s in prior.SEEDS:
            for source in prior.HELD_SOURCES:
                with np.load(folder / f"{prefix}_seed{s}_{source}.npz", allow_pickle=False) as cache:
                    assert cache["z_base_all"].shape == (7112,)
                    assert cache["h_glob_all"].shape[0] == 7112
                    if "rows" in cache:
                        assert np.array_equal(cache["rows"], data["rows"])
        with np.load(folder / f"{prefix}_seed{seed}_{held}.npz", allow_pickle=False) as cache:
            args = (torch.as_tensor(cache["z_base_all"], device=device),
                    torch.as_tensor(cache["h_glob_all"], device=device), float(cache["best_s1_ap"]))
        replay = partial(prior.train_stage2_on_frozen, *args, clean[LOWRANK[4]], fit, val,
                         target, data["y"], data["source"], seed, device, smoke=True)
        a, b = replay(), replay()
        diff = max(float(np.max(np.abs(a[key] - b[key]))) for key in ("val_probs", "tgt_probs"))
        print(f"GPU_REPLAY {name} {diff:.3e}", flush=True)
        assert diff == 0
        result = prior.eval_backbone_suite(name, folder, prefix, data, clean, gain, affine, ARMS, pairs, device)
        result["gpu_replay_max_abs"] = diff
        summary["backbones"][name] = result
        write_json(output / f"{name}.json", result)
    write_json(output / "summary.json", summary)
    print("STAGE2_ALL_DONE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "precompute_and_incart", "train_stage2"), required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(args.project_root)
    if args.mode == "smoke":
        precompute(args.project_root, args.output_dir, data, args.workers, smoke=True)
    elif args.mode == "precompute_and_incart":
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        smoke = json.loads((args.output_dir / "smoke.json").read_text())
        assert smoke["script_sha256"] == prior.sha256_file(SOURCE)
        enforce_math(smoke)
        if not (args.output_dir / "features.npz").exists():
            precompute(args.project_root, args.output_dir, data, args.workers, smoke=False)
        incart_suite(args.project_root, args.output_dir, args.workers)
    else:
        train(args.project_root, args.output_dir, data)


if __name__ == "__main__":
    main()
