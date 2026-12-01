"""Frozen W0 features from explicitly valid 100-Hz ECG frames."""
import numpy as np
import neurokit2 as nk
import config as C
import riemann as R
from features import highpass, detect_r


def covariance(x):
    s=np.cov(x,bias=False);c=.95*s+.05*np.trace(s)/8*np.eye(8)
    if not np.isfinite(c).all() or np.linalg.eigvalsh(c).min()<=0:
        raise ValueError('non-positive fixed-shrinkage covariance')
    return c


def extract_record(signal,valid_samples):
    """Extract 29 raw markers, RR, morphology and original neural windows.

    Only a verified contiguous prefix is supported; non-prefix validity is not
    silently converted to a length. Returns explicit failure via exceptions.
    """
    signal=np.asarray(signal); valid=np.asarray(valid_samples)
    if signal.shape!=(12,1000) or valid.shape!=(1000,) or valid.dtype!=np.bool_:
        raise ValueError('invalid signal or valid mask shape/type')
    length=int(valid.sum())
    if length<=30 or not np.array_equal(valid,np.arange(1000)<length):
        raise ValueError('non-contiguous or short verified valid frames')
    independent=signal[C.INDEP_IDX,:length]
    if not np.isfinite(independent).all():raise ValueError('nonfinite independent lead')
    if np.any(np.ptp(independent,axis=1)==0):raise ValueError('constant independent lead')
    if not np.isfinite(signal[:, :length]).all():raise ValueError('nonfinite 12-lead signal')
    filtered=highpass(signal,length)[C.INDEP_IDX]; peaks=detect_r(filtered,length)
    complete=peaks[(peaks>=10)&(peaks+15<=length)]
    if len(complete)<3:raise ValueError('fewer than three complete W0 beats')
    beats=np.stack([filtered[:,r-10:r+15] for r in complete]);samples=np.concatenate(list(beats),axis=1)
    corr=np.corrcoef(samples);pearson=np.arctanh(np.clip(corr[np.triu_indices(8,1)],-1+1e-7,1-1e-7))
    if not np.isfinite(pearson).all():raise ValueError('nonfinite Pearson feature')
    beat_cov=np.stack([covariance(b) for b in beats]);center=R.mean_riemann(beat_cov)
    dispersion=float(np.mean(R.distance_riemann(center,beat_cov)**2))
    if not np.isfinite(dispersion) or dispersion<0:raise ValueError('invalid AIRM dispersion')
    morphology=[]; morphology_failure=None
    try:
        _,waves=nk.ecg_delineate(filtered[1],rpeaks=complete,sampling_rate=100,method='dwt',show=False)
        on=np.asarray(waves['ECG_R_Onsets'],float);off=np.asarray(waves['ECG_R_Offsets'],float)
        widths=(off-on)*10;widths=widths[np.isfinite(widths)&(widths>0)]
        morphology.append(float(np.median(widths)) if len(widths) else np.nan)
        if not len(widths):morphology_failure='no_valid_onset_offset'
    except Exception as exc:
        morphology.append(np.nan);morphology_failure=f'{type(exc).__name__}: {exc}'
    for lead in range(8):
        b=beats[:,lead,:];amp=np.ptp(b,axis=1);area=np.sum(np.abs(b),axis=1)/100
        pos,neg=np.max(b,axis=1),-np.min(b,axis=1)
        ratio=np.divide(pos,neg,out=np.full_like(pos,np.nan),where=neg>0)
        morphology.extend([np.median(amp),np.median(area),np.nanmedian(ratio) if np.isfinite(ratio).any() else np.nan])
    rr=np.full(7,np.nan,dtype=float); rr[6]=float(len(peaks)<3)
    if len(peaks)>=3:
        rri=np.diff(peaks)/C.FS
        if rri.min()<=0:raise ValueError('nonpositive RR interval')
        rr[:6]=[len(peaks)/(length/C.FS)*60,np.median(rri),np.subtract(*np.percentile(rri,[75,25])),
                np.std(rri)/np.mean(rri),np.median(np.abs(np.diff(rri))),rri.max()/rri.min()]
    windows=np.zeros((4,1000),bool);windows[0]=valid
    for j,(a,b) in enumerate(C.BAND_WINDOWS.values(),1):
        for peak in peaks:
            lo,hi=peak+a,peak+b
            if lo>=0 and hi<=length:windows[j,lo:hi]=True
    return {'raw_geometry':np.r_[pearson,dispersion], 'rr':rr, 'morphology':np.asarray(morphology),
            'window_masks':windows,'peaks':len(peaks),'complete_beats':len(complete),
            'morphology_failure':morphology_failure}
