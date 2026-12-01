"""Approved 30-identity queue; execution requires an explicit queue command."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from marker_protocol import SOURCES

METHODS = tuple('B'+str(i) for i in range(1,5)) + tuple('N'+str(i) for i in range(1,7))


def allocation(path, expected_sha):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha: raise ValueError('allocation hash mismatch')
    tasks=json.loads(raw)['tasks']; expected={(m,s,42) for m in METHODS for s in SOURCES}
    ids=[(t['method'],t['validation_source'],t['seed']) for t in tasks]
    if len(ids)!=30 or set(ids)!=expected or len(set(ids))!=30: raise ValueError('invalid identity allocation')
    for t in tasks:
        if t['server'] not in ('yxz','lj') or t['resource'] != ('cpu' if t['method'].startswith('B') else 'gpu') or t['task_id'] != f"{t['method']}__{t['validation_source']}__seed42": raise ValueError('invalid task allocation')
    if any(sum(t['server']==s for t in tasks)!=15 for s in ('yxz','lj')): raise ValueError('invalid server allocation')
    return tasks


def run_task(method, source, data, output, device, smoke=False):
    if method.startswith('B'):
        from marker_baselines import run_marker_baseline_task
        result=run_marker_baseline_task(method,data,source,output,smoke)
    else:
        from marker_train import train_marker_neural_task
        result=train_marker_neural_task(method,data,source,output,device,epochs=1 if smoke else 40,batch_size=8 if smoke else 128,smoke=smoke)
    if result.get('status', result.get('exit')) not in ('completed','NOT_APPLICABLE_NO_MARKERS'): raise RuntimeError('task reports failure')


def queue(tasks, server, data, root, smoke=False, limit=None):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    lock=root/('queue_'+server); lock.mkdir(exist_ok=False)
    selected=[t for t in tasks if t['server']==server]
    if limit is not None:
        if not smoke or limit<1: raise ValueError('limit requires smoke')
        selected=selected[:limit]
    lanes=[[t for t in selected if t['resource']=='cpu']]
    gpu=[t for t in selected if t['resource']=='gpu']; lanes.extend(gpu[i::4] for i in range(4))
    def run_lane(pair):
        lane,device=pair
        for t in lane:
            task=t['task_id']; tasklock=root/'locks'/task; tasklock.mkdir(parents=True,exist_ok=False)
            output=root/'tasks'/task
            if output.exists(): raise FileExistsError(output)
            args=[sys.executable,str(Path(__file__).resolve()),'task','--method',t['method'],'--source',t['validation_source'],'--data',str(data),'--output',str(output),'--device',device]
            if smoke: args.append('--smoke')
            with (tasklock/'task.log').open('x') as log: code=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT).returncode
            (tasklock/'exit.json').write_text(json.dumps({'exit_code':code,'task_id':task,'smoke':smoke}))
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(run_lane,zip(lanes,['cpu','cuda:0','cuda:1','cuda:2','cuda:3'])))


def summarize(tasks, root, output):
    root=Path(root); rows=[]
    for t in tasks:
        task=t['task_id']; exitfile=root/'locks'/task/'exit.json'; resultfile=root/'tasks'/task/'result.json'
        row={**t,'status':'pending','exit_code':'','macro_auroc':'','macro_ap':'','macro_f1':'','macro_sensitivity':'','macro_specificity':'','per_target_json':''}
        if exitfile.exists():
            ex=json.loads(exitfile.read_text()); row['exit_code']=ex['exit_code']; row['status']='failed' if ex['exit_code'] else 'incomplete'
            if ex['exit_code']==0 and resultfile.exists():
                result=json.loads(resultfile.read_text()); row['status']='smoke_only' if ex.get('smoke') else result.get('status',result.get('exit','incomplete'))
                metrics=result.get('metrics',{}); macro=result.get('macro') or metrics.get('macro') or {}
                for name in ('auroc','ap','f1','sensitivity','specificity'): row['macro_'+name]=macro.get(name,'')
                row['per_target_json']=json.dumps(metrics.get('per_class',result.get('targets',{})),ensure_ascii=False)
        elif (root/'locks'/task).exists(): row['status']='running_or_incomplete'
        rows.append(row)
    with Path(output).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    t=sub.add_parser('task'); t.add_argument('--method',choices=METHODS,required=True); t.add_argument('--source',choices=SOURCES,required=True); t.add_argument('--data',required=True); t.add_argument('--output',required=True); t.add_argument('--device',required=True); t.add_argument('--smoke',action='store_true')
    for name in ('queue','summary'):
        q=sub.add_parser(name); q.add_argument('--allocation',required=True); q.add_argument('--sha256',required=True); q.add_argument('--root',required=True)
        if name=='queue': q.add_argument('--server',choices=('yxz','lj'),required=True); q.add_argument('--data',required=True); q.add_argument('--smoke',action='store_true'); q.add_argument('--limit',type=int)
        else: q.add_argument('--output',required=True)
    a=p.parse_args()
    if a.cmd=='task': run_task(a.method,a.source,a.data,a.output,a.device,a.smoke)
    elif a.cmd=='queue': queue(allocation(a.allocation,a.sha256),a.server,a.data,a.root,a.smoke,a.limit)
    else: summarize(allocation(a.allocation,a.sha256),a.root,a.output)
