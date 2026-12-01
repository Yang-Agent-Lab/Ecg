"""Prepare only the frozen development rows; execute on LJ, never on E/Georgia."""
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

ROOT = Path('<SERVER_CODE_ROOT>')
SCRATCH = ROOT / '.scratch'
OUT = SCRATCH / '20261127-deepecg-ssl-zero-overlap-screen'
DATA = ROOT / 'execution/stable-geometry-20261105-v1/data-science-three-source-20261106-v1'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ('tv_250hz_mv.npy', 'tv_padding_mask.npy', 'prepare_tv_receipt.json', 'tv_250hz_mv.tmp.npy', 'tv_padding_mask.tmp.npy'):
        if (OUT / name).exists():
            raise FileExistsError(f'refusing to overwrite {OUT / name}')
    with np.load(SCRATCH / '20261127-crossband-spd-and-geodesic-inflection-6seed/features_batch_c.npz') as c, np.load(SCRATCH / '20261127-subband25-pure-metric-and-learnable-w-6seed/features_part1.npz') as j:
        rows, role, source = (j[k].copy() for k in ('rows', 'role', 'source'))
        assert all(np.array_equal(c[k], j[k]) for k in ('rows', 'role', 'source'))
    assert len(rows) == 7112 and len(np.unique(rows)) == 7112
    assert set(role.tolist()) <= {'T', 'V'} and set(source.tolist()) == {'PTB-XL', 'Chapman-Ningbo', 'CPSC'}
    assert (role == 'V').sum() == 1764
    signals = np.load(DATA / 'signals.npy', mmap_mode='r')
    valid = np.load(DATA / 'valid_samples.npy', mmap_mode='r')
    assert rows.min() >= 0 and rows.max() < len(signals) and len(valid) == len(signals)
    # Temporary files prevent an interrupted preparation looking complete.
    waves = np.lib.format.open_memmap(OUT / 'tv_250hz_mv.tmp.npy', mode='w+', dtype='float32', shape=(len(rows), 12, 2500))
    masks = np.lib.format.open_memmap(OUT / 'tv_padding_mask.tmp.npy', mode='w+', dtype='bool', shape=(len(rows), 2500))
    sos = butter(4, 0.5, fs=100, btype='highpass', output='sos')
    power = {s: [] for s in np.unique(source)}
    short = 0
    for i, row in enumerate(rows):
        mask = np.asarray(valid[row], dtype=bool)
        n = int(mask.sum())
        assert n in (900, 1000) and mask[:n].all() and not mask[n:].any()
        if n == 900:
            assert source[i] == 'CPSC'
            short += 1
        x = np.asarray(signals[row, :, :n], dtype=np.float64)
        assert x.shape == (12, n) and np.isfinite(x).all()
        x = resample_poly(sosfiltfilt(sos, x, axis=-1), 5, 2, axis=-1).astype(np.float32)
        assert x.shape == (12, n * 5 // 2) and np.isfinite(x).all()
        waves[i] = 0
        waves[i, :, :x.shape[1]] = x
        masks[i] = True
        masks[i, :x.shape[1]] = False
        power[source[i]].append(float(np.mean(x[0].astype(np.float64) ** 2)))
    assert short == 2
    waves.flush(); masks.flush()
    del waves, masks
    (OUT / 'tv_250hz_mv.tmp.npy').replace(OUT / 'tv_250hz_mv.npy')
    (OUT / 'tv_padding_mask.tmp.npy').replace(OUT / 'tv_padding_mask.npy')
    receipt = {'status': 'PASS', 'rows': len(rows), 'validation_rows': int((role == 'V').sum()), 'short_records': short, 'nonfinite': 0, 'source_counts': {s: int((source == s).sum()) for s in power}, 'lead_I_median_highpass_power_mv2': {s: float(np.median(v)) for s, v in power.items()}, 'scope': 'frozen T/V row indices only', 'power_interpretation': 'reported for review; no unregistered acceptance threshold'}
    (OUT / 'prepare_tv_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)

if __name__ == '__main__':
    main()
