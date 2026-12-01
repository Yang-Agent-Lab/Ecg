"""Development and locked-evaluation CPU primitives; importing does not change device settings."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt
from sklearn.covariance import ledoit_wolf
from threadpoolctl import threadpool_limits

BASE = Path('<SERVER_DATA_ROOT>')
DATA = BASE / '01_core_datasets/data-science-three-source-20261106-v1'
SPLITS = Path('<SERVER_CODE_ROOT>/execution/pvc-sourcewise-development-20261116-v1/splits')
SELECT = [0, 1, 6, 7, 8, 9, 10, 11]
HP = butter(2, .5, btype='highpass', fs=100, output='sos')
BAND = butter(4, (5, 18), btype='bandpass', fs=100, output='sos')


def _peaks(raw, valid):
    x = sosfiltfilt(HP, raw[:, :valid].astype(np.float64), axis=1)
    e = uniform_filter1d(np.sum(np.diff(x, axis=1)**2, axis=0), size=5)
    if e.max() <= 0:
        return np.array([], dtype=int)
    peaks, _ = find_peaks(e, height=.3*np.percentile(e, 98), distance=30)
    amp = np.sum(np.abs(x), axis=0)
    return np.unique(np.array([max(0, p-3)+int(np.argmax(amp[max(0,p-3):min(valid,p+4)])) for p in peaks], dtype=int))


def _mech_one(args):
    wave, mask = args
    valid = min(int(np.sum(mask)), 1000)
    if valid < 80:
        return np.nan, np.nan, np.nan, np.nan, False
    raw = np.asarray(wave[SELECT, :valid], dtype=np.float64)
    peaks = _peaks(raw, valid)
    peaks = peaks[(peaks >= 10) & (peaks + 38 <= valid)]
    filt = sosfiltfilt(BAND, raw, axis=-1)
    mats = []
    for t in peaks:
        c, _ = ledoit_wolf(filt[:, t-10:t+15].T, assume_centered=False)
        c = (c+c.T)*.5 + 1e-6*np.eye(8)
        s = np.sqrt(np.diag(c)); c = c/s[:, None]/s[None, :]
        mats.append((c+c.T)*.5 + 1e-6*np.eye(8))
    if len(mats) < 2:
        return np.nan, np.nan, np.nan, np.nan, False
    mats = np.asarray(mats); avg = mats.mean(axis=0)
    ev, u = np.linalg.eigh((avg+avg.T)*.5)
    if ev.min() <= 0: raise ValueError('non-positive mean covariance')
    ir = (u*(ev**-.5))@u.T
    white = np.array([(ir@x@ir+(ir@x@ir).T)*.5 for x in mats])
    h = white-np.eye(8); rad = np.linalg.norm(h, axis=(1,2))
    comm = np.linalg.norm(h[:-1]@h[1:]-h[1:]@h[:-1], axis=(1,2))
    denom = rad[:-1]*rad[1:]
    norm = np.divide(comm, denom, out=np.zeros_like(comm), where=denom>1e-12)
    return np.quantile(comm,.9), np.quantile(norm,.9), np.median(rad), np.quantile(rad,.9), True


def _map(fn, items, n_workers):
    with threadpool_limits(limits=1):
        if n_workers == 1: return list(map(fn, items))
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            return list(pool.map(fn, items, chunksize=12))


def extract_mech_metrics_cpu(signals, valid_samples, n_workers=8):
    if len(signals) != len(valid_samples): raise ValueError('length mismatch')
    result = _map(_mech_one, zip(signals, valid_samples), n_workers)
    return {key: np.asarray([r[i] for r in result], dtype=bool if i == 4 else float)
            for i, key in enumerate(('comm_p90','comm_norm_p90','radius_p50','radius_p90','valid_comm'))}


def _sym(a): return .5*(a+np.swapaxes(a,-1,-2))


def _cov(centered):
    cs = _sym(centered @ np.swapaxes(centered,1,2) / float(centered.shape[2])).astype(np.float64)
    rec = _sym(cs.mean(axis=0)); ev = np.linalg.eigvalsh(rec); tr = float(np.trace(rec))
    deg = not np.isfinite(tr) or tr <= 0 or ev[0] <= 1e-10*(tr/8.)
    if not np.isfinite(tr) or tr <= 0: rec = np.eye(8); cs = np.broadcast_to(rec,cs.shape).copy()
    elif deg: rec = _sym(rec+(1e-8*(tr/8.))*np.eye(8))
    return _sym(.95*cs+.05*rec[None,:,:]), deg


def _dist(c):
    ev, v = np.linalg.eigh(_sym(c)); ev = np.maximum(ev,1e-15)
    inv = _sym((v*(1./np.sqrt(ev))[...,None,:])@np.swapaxes(v,-1,-2))
    result = []
    for i in range(len(c)-1):
        e = np.maximum(np.linalg.eigvalsh(_sym(inv[i]@c[i+1:]@inv[i])),1e-15)
        result.extend(np.sqrt(np.sum(np.log(e)**2, axis=-1)))
    return np.asarray(result)


def _airm_one(args):
    wave, mask, row = args
    if not np.isfinite(wave).all() or not np.isfinite(mask).all(): return None, True, 'nonfinite_input'
    valid = max(min(int(np.sum(mask)),1000),30)
    x = np.zeros((8, wave.shape[1]), dtype=np.float64)
    if valid > 30:
        x[:, :valid] = sosfiltfilt(HP, np.asarray(wave[SELECT, :valid], dtype=np.float64), axis=1)
    # _peaks applies its own high-pass; detect directly on already filtered data.
    e = uniform_filter1d(np.sum(np.diff(x[:, :valid], axis=1)**2, axis=0), size=5)
    peaks = np.array([], dtype=int)
    if e.max() > 0:
        candidates, _ = find_peaks(e, height=.3*np.percentile(e, 98), distance=30)
        amp = np.sum(np.abs(x[:, :valid]), axis=0)
        peaks = np.unique(np.array([max(0,p-3)+int(np.argmax(amp[max(0,p-3):min(valid,p+4)])) for p in candidates], dtype=int))
    peaks = peaks[(peaks >= 10) & (peaks <= valid-15)]
    if len(peaks) < 3: return None, True, 'fewer_than_three_beats'
    windows = x[:, peaks[:, None] + np.arange(-10,15)].transpose(1,0,2)
    windows = windows - windows.mean(axis=2,keepdims=True)
    norms = np.linalg.norm(windows,axis=2,keepdims=True)
    good = (norms>0).all(axis=(1,2)) & np.isfinite(norms).all(axis=(1,2))
    windows = windows[good]
    if len(windows) < 3: return None, True, 'fewer_than_three_valid_beats'
    if len(windows) > 32:
        windows = windows[np.linspace(0,len(windows)-1,32).round().astype(int)]
    rng = np.random.default_rng(np.random.SeedSequence([20261201,int(row)]))
    d = np.exp(rng.uniform(np.log(.5),np.log(2.),size=8))
    while True:
        a = rng.normal(0.,1.,size=(8,8)); np.fill_diagonal(a,0.)
        w = np.diag(d)@(np.eye(8)+.15*a)
        if abs(np.linalg.det(w))>1e-2 and np.linalg.cond(w)<20.: break
    c, deg1 = _cov(windows); cp, deg2 = _cov(w@windows)
    before, after = _dist(c), _dist(cp)
    denom = np.linalg.norm(before)
    if denom == 0 or not np.isfinite(denom): return None, True, 'zero_or_nonfinite_original_distance_norm'
    value = float(np.linalg.norm(after-before)/denom)
    if not np.isfinite(value): return None, True, 'nonfinite_relative_distance'
    return value, bool(deg1 or deg2), None


def run_e8_airm_perturbation_cpu(signals, valid_samples, row_indices, n_workers=8):
    if len(signals)!=len(valid_samples) or len(signals)!=len(row_indices): raise ValueError('length mismatch')
    if not len(signals): raise ValueError('empty input')
    result = _map(_airm_one, zip(signals,valid_samples,row_indices), n_workers)
    errors = np.asarray([x[0] for x in result if x[0] is not None]); deg = sum(x[1] for x in result)
    non_computable = [{'row_index':int(row), 'reason':x[2]} for row, x in zip(row_indices, result) if x[0] is None]
    n = len(errors)
    maximum = float(np.max(errors)) if n else None
    return {'window_definition':'historical_20261124_highpass_rpeak_beat_window_m10_p15_fixed_across_perturbation',
            'median_rel_l2':float(np.median(errors)) if n else None, 'p95_rel_l2':float(np.quantile(errors,.95)) if n else None,
            'max_rel_l2':maximum, 'frac_le_1e8':float(np.mean(errors<=1e-8)) if n else None,
            'degenerate_count':int(deg), 'n_records':len(result), 'n_computable':n,
            'non_computable_count':len(non_computable), 'non_computable_records':non_computable,
            'passes_le_1e8':bool(deg == 0 and n == len(result) and maximum is not None and maximum <= 1e-8)}


def _selftest():
    with (DATA/'records.csv').open(newline='') as f: records = list(csv.DictReader(f))
    rows=[]
    for source in ('PTB-XL','Chapman-Ningbo','CPSC'):
        split=json.loads((SPLITS/(source+'.json')).read_text())['splits']
        inds=split['V']['row_indices']
        for i in inds:
            assert records[i]['source']==source and int(records[i]['row_index'])==i
            assert 'georgia' not in str(records[i]).lower()
        rows.extend(inds)
    assert len(rows)==len(set(rows))==1764
    sig=np.load(DATA/'signals.npy',mmap_mode='r',allow_pickle=False)[rows]
    valid=np.load(DATA/'valid_samples.npy',mmap_mode='r',allow_pickle=False)[rows]
    actual=extract_mech_metrics_cpu(sig,valid,8)
    z=np.load(BASE/'05_wuke_step1_cpu_check/dev7112_commutator_cache.npz',allow_pickle=False)
    r=np.load(BASE/'07_paper_supplements_dev/part_b_af_pac_radius_cases/radius_dev7112.npz',allow_pickle=False)
    def align(cache):
        ids=cache['rows']; assert len(set(ids.tolist()))==len(ids)
        lookup={int(row):i for i,row in enumerate(ids)}
        return np.array([lookup[i] for i in rows])
    zi,ri=align(z),align(r); mask=actual['valid_comm']
    assert np.array_equal(mask,z['valid_comm'][zi]); errors={}
    for key,cache,idx in [('comm_p90',z,zi),('comm_norm_p90',z,zi),('radius_p50',r,ri),('radius_p90',r,ri)]:
        expected=cache[key][idx]; assert np.array_equal(mask,np.isfinite(expected))
        err=float(np.max(np.abs(actual[key][mask]-expected[mask]))); assert err<1e-6,(key,err)
        errors[key]=err
    e8=run_e8_airm_perturbation_cpu(sig,valid,rows,8)
    assert all(np.isfinite(e8[k]) for k in ('median_rel_l2','p95_rel_l2','max_rel_l2','frac_le_1e8')) and e8['degenerate_count']==0
    assert e8['max_rel_l2']<1e-6
    report={'status':'passed','n_records':len(rows),'valid_comm_count':int(mask.sum()),'valid_comm_match':True,
            'mechanism_max_abs_errors':errors,'airm':e8,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'locked_e_accessed':False,'georgia_accessed':False,
            'airm_covariance_alpha':0.05,'perturbation_seed':'SeedSequence([20261201, row_index])',
            'data_scope':'three sources, V rows only; Georgia excluded'}
    out=BASE/'06_locked_eval_e/prep/dryrun/mech_and_airm_selftest_receipt.json'
    with out.open('w') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    import os
    os.environ['CUDA_VISIBLE_DEVICES']=''
    parser=argparse.ArgumentParser(); parser.add_argument('--self-test-dev',action='store_true')
    args=parser.parse_args()
    if args.self_test_dev: _selftest()
    else: parser.error('specify --self-test-dev')
