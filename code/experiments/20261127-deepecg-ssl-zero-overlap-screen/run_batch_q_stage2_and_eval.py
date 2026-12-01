#!/usr/bin/env python3
"""Batch Q preliminary historical audit; Stage 2 is deliberately not implemented."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from scipy.special import logit, expit

ROOT = Path('<SERVER_CODE_ROOT>')
H = ROOT / '.scratch/20261127-dual-engine-unified-081-074-6seed'
ARM = 'unified_strong_base_disagree_arb'
HERE = ROOT / '.scratch/20261127-deepecg-ssl-zero-overlap-screen'
J = ROOT / '.scratch/20261127-subband25-pure-metric-and-learnable-w-6seed'
CANDIDATES = ('deepecg_ssl_linear', 'deepecg_ssl_top_ft_k2', 'deepecg_ssl_top_ft_k4')
ARMS = ('deepecg_plus_no_geo_sham', 'deepecg_plus_same_w_euc',
        'deepecg_plus_riem_shuffled', 'deepecg_plus_same_w_riem')
SCOPE = ('held source 100% excluded; non-target V reused for arm selection, tri-engine mix weight, '
         'existing Stage 2 checkpoints and temperature calibration (not full-pipeline patient OOF)')


def historical_audit():
    """Compare frozen seed-101 H predictions against its full precision summary."""
    os.chdir(ROOT)
    spec = importlib.util.spec_from_file_location('batch_h_q_audit', H / 'run_batch_h.py')
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    data = h.inputs.load_data()
    if set(data['role']) != {'T', 'V'} or len(data['rows']) != 7112:
        raise RuntimeError('Unexpected frozen development data scope')
    ix = np.flatnonzero(data['role'] == 'V')
    with np.load(H / 'target_predictions.npz', allow_pickle=False) as z:
        h.inputs.identity(z['rows'], data['rows'][ix], 'Batch H validation rows')
        prediction = z[ARM][0].copy()
    mask = data['site'][ix] != 'cpsc_supplemental'
    y = data['y4'][ix][mask]
    if len(y) != 1556 or not np.isfinite(prediction).all():
        raise RuntimeError('Invalid history predictions or pooled cohort')
    ap = [float(average_precision_score(y[:, j], prediction[mask, j])) for j in range(4)]
    actual = {'PVC': ap[0], 'macro_AP': float(np.mean(ap))}
    ref = json.loads((H / 'summary_20261127_dual_engine_unified.json').read_text())['arms'][ARM]['by_seed']['101']
    expected = {'PVC': ref['PVC']['AP'], 'macro_AP': ref['macro_AP']}
    errors = {key: abs(actual[key] - expected[key]) for key in actual}
    if max(errors.values()) >= 1e-6:
        raise RuntimeError(f'Historical audit mismatch: {errors}')
    if f"{actual['PVC']:.4f}" != '0.8088' or f"{actual['macro_AP']:.4f}" != '0.7387':
        raise RuntimeError(f'Historical rounded display mismatch: {actual}')
    return {'actual': actual, 'expected': expected, 'absolute_errors': errors}


def load_h():
    os.chdir(ROOT)
    spec = importlib.util.spec_from_file_location('batch_h_q', H / 'run_batch_h.py')
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    return h


def lg(p):
    return logit(np.clip(p, 1e-12, 1 - 1e-12))


def mock_stage1(path, h, data):
    rows = np.flatnonzero(data['role'] == 'V')
    out = {'val_rows': data['rows'][rows], 'y_val': data['y4'][rows],
           'sources': data['source'][rows], 'pooled_3main_mask': data['site'][rows] != 'cpsc_supplemental'}
    for arm in CANDIDATES:
        out[arm + '_probs_cal_val'] = np.zeros((len(rows), 4))
        out[arm + '_logits_val'] = np.zeros((len(rows), 4))
    positions = {int(row): i for i, row in enumerate(rows)}
    for f, held in enumerate(h.inputs.HELD):
        _, val, tgt = h.inputs.fold(data, held)
        with np.load(h.OLD / f'formal_101_{held}.npz', allow_pickle=False) as z:
            h.inputs.identity(z['val_rows'], data['rows'][val], 'historical val')
            h.inputs.identity(z['target_rows'], data['rows'][tgt], 'historical target')
            pv, pt = [z[f'fm_ft_mt4_only__{i}'].copy() for i in (0, 1)]
        ix = [positions[int(i)] for i in tgt]
        out[f'nontarget_v_rows_fold{f}'] = data['rows'][val]
        for arm in CANDIDATES:
            out[f'{arm}_nontarget_v_probs_cal_fold{f}'] = pv.copy()
            out[f'{arm}_nontarget_v_logits_fold{f}'] = lg(pv)
            out[arm + '_probs_cal_val'][ix] = pt
            out[arm + '_logits_val'][ix] = lg(pt)
    np.savez_compressed(path, **out)


def run_stage2(stage1, outdir, h, data, feat, audit, bootstrap=True):
    rows = np.flatnonzero(data['role'] == 'V')
    pos = {int(r): i for i, r in enumerate(rows)}
    names = [m + '__' + a for m in ('replace_fm', 'tri_engine') for a in ARMS]
    predictions = {n: np.full((len(rows), 4), np.nan) for n in names}
    alerts = {n: np.zeros((len(rows), 4), dtype=bool) for n in names}
    specific = {n: np.zeros((len(rows), 4), dtype=bool) for n in names}
    meta, diagnostics = {}, []
    with np.load(stage1, allow_pickle=False) as stage:
        h.inputs.identity(stage['val_rows'], data['rows'][rows], 'stage1 val rows')
        h.inputs.identity(stage['y_val'], data['y4'][rows], 'stage1 labels')
        h.inputs.identity(stage['sources'], data['source'][rows], 'stage1 sources')
        h.inputs.identity(stage['pooled_3main_mask'], data['site'][rows] != 'cpsc_supplemental', 'stage1 cohort')
        for f, held in enumerate(h.inputs.HELD):
            _, val, tgt = h.inputs.fold(data, held)
            h.inputs.identity(stage[f'nontarget_v_rows_fold{f}'], data['rows'][val], 'stage1 non-target rows')
            ix = np.asarray([pos[int(r)] for r in tgt])
            y = data['y4'][val].astype(int)
            candidates = {a: stage[f'{a}_nontarget_v_probs_cal_fold{f}'].copy() for a in CANDIDATES}
            for a, p in candidates.items():
                if p.shape != y.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
                    raise ValueError(f'invalid non-target probabilities: {held} {a}')
            candidate_ap = {a: [float(average_precision_score(y[:, j], p[:, j])) for j in range(4)] for a, p in candidates.items()}
            best = max(CANDIDATES, key=lambda a: np.mean(candidate_ap[a]))
            dee = [candidates[best], stage[best + '_probs_cal_val'][ix].copy()]
            if dee[1].shape != (len(tgt), 4) or not np.isfinite(dee[1]).all() or np.any((dee[1] < 0) | (dee[1] > 1)):
                raise ValueError('invalid target probabilities')
            with np.load(h.OLD / f'formal_101_{held}.npz', allow_pickle=False) as z:
                h.inputs.identity(z['val_rows'], data['rows'][val], 'historical val')
                h.inputs.identity(z['target_rows'], data['rows'][tgt], 'historical target')
                fm = [z[f'fm_ft_mt4_only__{k}'].copy() for k in (0, 1)]
                orig = [z[f'bigru_mt4_3axis_riem_raw__{k}'].copy() for k in (0, 1)]
                # Historical no-geometry BiGRU probabilities, not the fused sham prediction.
                no_geo = [z[f'bigru_mt4_base__{k}'].copy() for k in (0, 1)]
            bases = {'no_geo': no_geo}
            for key in ('fixed_w_euc_exact', 'fixed_w_riem_ref'):
                pair = [x.copy() for x in orig]
                with np.load(J / 'training' / 'seed101' / f'{held}__{key}.npz', allow_pickle=False) as z:
                    h.inputs.identity(z['val_idx'], val, 'batch J val')
                    h.inputs.identity(z['tgt_idx'], tgt, 'batch J target')
                    pair[0][:, 0], pair[1][:, 0] = z['val_probs_cal'], z['tgt_probs_cal']
                bases[key] = pair
            weights = []
            for j in range(4):
                losses = []
                for w in np.linspace(0, 1, 21):
                    z = (1-w)*lg(fm[0][:, j]) + w*lg(dee[0][:, j])
                    losses.append(float(np.mean(np.logaddexp(0, z) - y[:, j]*z)))
                weights.append(float(np.linspace(0, 1, 21)[np.argmin(losses)]))
            mixed = [expit((1-np.asarray(weights))*lg(fm[k]) + np.asarray(weights)*lg(dee[k])) for k in (0, 1)]
            group = np.char.add(np.char.add(data['source'][val], '::'), data['groups'][val])
            meta[str(held)] = {'selected_arm': best, 'non_target_ap': candidate_ap, 'mix_weights': weights}
            for mode, wave in (('replace_fm', dee), ('tri_engine', mixed)):
                for arm, base, local in ((ARMS[0], 'no_geo', None), (ARMS[1], 'fixed_w_euc_exact', 'e_euc'),
                                         (ARMS[2], 'fixed_w_riem_ref', 'e_shuf'), (ARMS[3], 'fixed_w_riem_ref', 'e_riem')):
                    n = mode + '__' + arm
                    local_features = np.zeros_like(feat['e_riem']) if local is None else feat[local]
                    xv, xt = [np.stack((lg(wave[k]), lg(bases[base][k])), axis=-1) for k in (0, 1)]
                    for j in range(4):
                        ov, pt, info = h.b.nested_predict(xv[:, j], local_features[val], y[:, j], group,
                                                          xt[:, j], local_features[tgt], 10100+j*10)
                        predictions[n][ix, j] = pt
                        alerts[n][ix, j] = pt >= h.inputs.axis.val_threshold(y[:, j], ov)
                        specific[n][ix, j] = pt >= h.evaluate.sp95_threshold(y[:, j], ov)
                        diagnostics.append(info)
            print('STAGE2_FOLD_DONE', held, flush=True)
    if any(not np.isfinite(p).all() for p in predictions.values()):
        raise ValueError('missing/nonfinite predictions')
    nonconvergence = sum(int(d['optimizer_nonconvergence']) for d in diagnostics)
    zero_error = max(float(d['zero_beta_max_error']) for d in diagnostics)
    if nonconvergence or zero_error != 0:
        raise RuntimeError(f'failed diagnostics: {nonconvergence}, {zero_error}')
    y = data['y4'][rows].astype(int)
    mask = data['site'][rows] != 'cpsc_supplemental'
    groups = np.char.add(np.char.add(data['source'][rows][mask], '::'), data['groups'][rows][mask])
    _, inv = np.unique(groups, return_inverse=True)
    if (int(mask.sum()), int(y[mask, 0].sum()), int(y[mask, 1].sum()), len(np.unique(inv))) != (1556, 90, 61, 1484):
        raise ValueError('unexpected frozen pooled cohort')
    cohorts = {'pooled_3main': mask}
    for site in np.unique(data['site'][rows]):
        cohorts[str(site)] = data['site'][rows] == site
    metrics = {}
    with np.load(stage1, allow_pickle=False) as stage:
        candidate_diagnostics = {}
        for arm in CANDIDATES:
            p = stage[arm + '_probs_cal_val']
            if p.shape != y.shape or not np.isfinite(p).all():
                raise ValueError(f'invalid fixed candidate {arm}')
            candidate_diagnostics[arm] = {str(t): float(average_precision_score(y[mask, j], p[mask, j])) for j, t in enumerate(h.inputs.TASKS)}
            candidate_diagnostics[arm]['macro_AP'] = float(np.mean(list(candidate_diagnostics[arm].values())))
    for cohort, select in cohorts.items():
        yy = y[select]
        metrics[cohort] = {}
        for n in names:
            pp = predictions[n][select]
            result = {}
            for j, task in enumerate(h.inputs.TASKS):
                flags = alerts[n][select, j]
                tp = int((yy[:, j]*flags).sum())
                result[task] = {'AP': float(average_precision_score(yy[:, j], pp[:, j])),
                                'Brier': float(np.mean((yy[:, j]-pp[:, j])**2)),
                                'F1_at_tau_V': float(2*tp/max(1, yy[:, j].sum()+flags.sum())),
                                'Rec_at_Sp95': float((yy[:, j]*specific[n][select, j]).sum()/max(1, yy[:, j].sum()))}
            result['macro_AP'] = float(np.mean([result[t]['AP'] for t in h.inputs.TASKS]))
            metrics[cohort][n] = result
    contrasts = {}
    if bootstrap:
        ng = len(np.unique(inv))
        draws = np.random.default_rng(488001).multinomial(ng, np.full(ng, 1/ng), size=10000).astype(np.int16)
        boots = {n: [h.evaluate.vectorized_ap_bootstrap(y[mask, j], predictions[n][mask, j], inv, draws) for j in range(4)] for n in names}
        for mode in ('replace_fm', 'tri_engine'):
            a = mode + '__' + ARMS[3]
            for control in ARMS[:3]:
                b = mode + '__' + control
                for j, endpoint in enumerate((*h.inputs.TASKS, 'macro_AP')):
                    ba = np.mean(boots[a], axis=0) if j == 4 else boots[a][j]
                    bb = np.mean(boots[b], axis=0) if j == 4 else boots[b][j]
                    delta = metrics['pooled_3main'][a]['macro_AP'] - metrics['pooled_3main'][b]['macro_AP'] if j == 4 else metrics['pooled_3main'][a][endpoint]['AP'] - metrics['pooled_3main'][b][endpoint]['AP']
                    d = ba-bb
                    contrasts[f'{a}_minus_{b}:{endpoint}'] = {'delta': float(delta), 'ci95': np.quantile(d, [.025, .975]).tolist(),
                                                              'p_two_sided': float(min(1., 2*min(np.mean(d <= 0), np.mean(d >= 0))))}
    report = {'scope': SCOPE, 'historical_audit': audit, 'cohort_counts': {k: int(v.sum()) for k, v in cohorts.items()},
              'folds': meta, 'candidate_diagnostics': candidate_diagnostics, 'cohorts': metrics, 'paired_bootstrap': contrasts, 'bootstrap_draws': 10000 if bootstrap else 0,
              'optimizer_nonconvergence': nonconvergence, 'zero_beta_max_error': zero_error,
              'description': 'fixed W 16 to 8 dual-band riemann versus whitened euclidean; local 8-lead event features from h.setup()'}
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / 'summary_batch_q.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    lines = ['# Batch Q', '', 'scope: ' + SCOPE, '', '| cohort | arm | PVC AP | PAC AP | AF AP | RBBB AP | macro AP |', '|---|---|---:|---:|---:|---:|---:|']
    for cohort, arms in metrics.items():
        for name, m in arms.items():
            lines.append('| ' + cohort + ' | ' + name + ' | ' + ' | '.join(f"{m[t]['AP']:.6f}" for t in h.inputs.TASKS) + f" | {m['macro_AP']:.6f} |")
    lines += ['', '## Operating points', '', '| cohort | arm | disease | Brier | Rec@Sp95 | F1@tau V |', '|---|---|---|---:|---:|---:|']
    for cohort, arms in metrics.items():
        for name, m in arms.items():
            for task in h.inputs.TASKS:
                z = m[task]
                lines.append(f"| {cohort} | {name} | {task} | {z['Brier']:.6f} | {z['Rec_at_Sp95']:.6f} | {z['F1_at_tau_V']:.6f} |")
    lines += ['', '## Candidate diagnostics', '', '```json', json.dumps(candidate_diagnostics, indent=2), '```', '', '## Paired bootstrap', '', '```json', json.dumps(contrasts, indent=2), '```']
    (outdir / 'tables_batch_q.md').write_text('\n'.join(lines) + '\n')
    np.savez_compressed(outdir / 'batch_q_stage2_predictions.npz', rows=data['rows'][rows], **predictions)
    return report, predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-history', action='store_true')
    parser.add_argument('--stage1-npz', type=Path, default=HERE / 'stage1_predictions.npz')
    parser.add_argument('--out-dir', type=Path, default=HERE)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.audit_history:
        print(json.dumps(historical_audit(), indent=2, allow_nan=False))
        return
    audit = historical_audit()
    h = load_h()
    data, feat = h.setup()
    if args.dry_run:
        tmp = args.out_dir / 'dry_run_tmp'
        if tmp.exists():
            raise FileExistsError(f'refusing to overwrite {tmp}')
        tmp.mkdir(parents=True)
        try:
            mock_stage1(tmp / 'stage1_predictions.npz', h, data)
            runs = [run_stage2(tmp / 'stage1_predictions.npz', tmp / f'run{i}', h, data, feat, audit, bootstrap=True) for i in (1, 2)]
            a, b = runs[0][1], runs[1][1]
            replay = max(float(np.max(np.abs(a[k]-b[k]))) for k in a)
            m = runs[0][0]['cohorts']['pooled_3main']['replace_fm__deepecg_plus_same_w_riem']
            history_error = max(abs(m['PVC']['AP']-audit['actual']['PVC']), abs(m['macro_AP']-audit['actual']['macro_AP']))
            receipt = {'historical_audit': audit, 'replace_fm_history_max_abs_error': history_error,
                       'prediction_replay_max_abs_error': replay,
                       'optimizer_nonconvergence': sum(r[0]['optimizer_nonconvergence'] for r in runs),
                       'zero_beta_max_error': max(r[0]['zero_beta_max_error'] for r in runs),
                       'nonfinite_count': sum(int((~np.isfinite(v)).sum()) for _, p in runs for v in p.values())}
            receipt['passed'] = max(audit['absolute_errors'].values()) == 0 and history_error < 1e-6 and replay == 0 and receipt['optimizer_nonconvergence'] == 0 and receipt['zero_beta_max_error'] == 0 and receipt['nonfinite_count'] == 0
            (args.out_dir / 'dry_run_stage2_receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
            if not receipt['passed']:
                raise RuntimeError(f'dry-run acceptance failed: {receipt}')
            print(json.dumps(receipt, indent=2), flush=True)
        finally:
            shutil.rmtree(tmp)
    else:
        run_stage2(args.stage1_npz, args.out_dir, h, data, feat, audit)


if __name__ == '__main__':
    main()
