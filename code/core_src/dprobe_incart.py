"""Bounded PhysioNet INCART recovery and source-backed metadata probes."""
import argparse, concurrent.futures, hashlib, json, re, time
from pathlib import Path
from urllib.request import Request, urlopen
import wfdb

URL='https://physionet.org/files/incartdb/1.0.0/'
def fetch(name,root):
    with urlopen(Request(URL+name,headers={'User-Agent':'ECG-research-incart/1.0'}),timeout=60) as r: data=r.read()
    path=root/name
    with path.open('xb') as f:f.write(data)
    return {'name':name,'url':URL+name,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}

def probe(root,record):
    h=wfdb.rdheader(str(root/record));ann=wfdb.rdann(str(root/record),'atr');sig=wfdb.rdrecord(str(root/record),sampto=min(int(h.fs*10),h.sig_len))
    patient=[]
    for c in h.comments:
        m=re.search(r'patient\s*(?:number|no\.?|#|id)?\s*[:#]?\s*(\d+)',c,re.I)
        if m:patient.append(int(m.group(1)))
    if h.n_sig!=12 or float(h.fs)!=257 or sig.p_signal.shape[1]!=12 or len(set(patient))!=1 or not 1<=patient[0]<=32:
        raise ValueError('header or patient metadata unavailable')
    return {'record':record,'patient_number':patient[0],'fs_hz':h.fs,'samples':h.sig_len,'lead_order':h.sig_name,'units':h.units,'adc_gain':h.adc_gain,
            'annotation_types':{s:ann.symbol.count(s) for s in sorted(set(ann.symbol))},'annotation_locations':'automatic; not manually calibrated',
            'annotation_types_provenance':'automatic labels manually corrected according to PhysioNet',
            'first_10s_shape':list(sig.p_signal.shape)}

def official_mapping(path):
    mapping={};patient=None
    for line in path.read_text().splitlines():
        m=re.fullmatch(r'\s*patient\s+(\d+)\s*',line,re.I)
        if m:patient=int(m.group(1));continue
        for rec in re.findall(r'\bI\d{2}\b',line):
            if patient is None or rec in mapping:raise ValueError('invalid official patient mapping')
            mapping[rec]=patient
    if len(mapping)!=75 or len(set(mapping.values()))!=32:raise ValueError('official patient mapping incomplete')
    return mapping

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if not 1<=a.workers<=4:raise ValueError('workers must be 1-4')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);raw=out/'raw';raw.mkdir();start=time.time()
    records=['I%02d'%i for i in range(1,76)];records=records[:1] if a.smoke else records
    files=['files-patients-diagnoses.txt','record-descriptions.txt']+[r+ext for r in records for ext in ('.hea','.dat','.atr')]
    done=[];fail=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(fetch,n,raw):n for n in files}
        with (out/'files.jsonl').open('x') as log:
            for f in concurrent.futures.as_completed(futures):
                try:item={'status':'ok',**f.result()};done.append(item)
                except Exception as e:item={'status':'failed','name':futures[f],'failure':f'{type(e).__name__}: {e}'};fail.append(item)
                log.write(json.dumps(item)+'\n');log.flush()
                if len(done)%20==0:print(json.dumps({'complete':len(done),'failed':len(fail),'total':len(files)}),flush=True)
    probes=[]
    try: mapping=official_mapping(raw/'files-patients-diagnoses.txt')
    except Exception as e:fail.append({'mapping_failure':f'{type(e).__name__}: {e}'});mapping={}
    for record in records:
        try:
            item=probe(raw,record)
            if mapping.get(record)!=item['patient_number']:raise ValueError('official mapping and header patient differ')
            probes.append(item)
        except Exception as e:fail.append({'record':record,'failure':f'{type(e).__name__}: {e}'})
    summary={'status':'RECOVERED_PENDING_REVIEW' if not fail else 'PARTIAL','source':URL,'records_expected':len(records),'files_ok':len(done),'failures':fail,'records':probes,'patient_count':len({r['patient_number'] for r in probes}),'elapsed_seconds':time.time()-start,'smoke':a.smoke}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));print(json.dumps({'status':summary['status'],'records_verified':len(probes),'patient_count':summary['patient_count'],'files_ok':len(done),'failures':len(fail)}),flush=True)
    if fail:raise SystemExit(1)
if __name__=='__main__':main()
