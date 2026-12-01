#!/usr/bin/env python3
"""Build verification inputs from the completed batch and actual frozen T/V rows."""
import csv, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path('<SERVER_CODE_ROOT>')
OUT=ROOT/'.scratch/20261127-pac-pwave-geo-and-af-route-6seed'
sys.path.insert(0,str(OUT))
import run_batch_i as run
summary=json.loads((OUT/'summary_20261127_pac_pwave.json').read_text())
assert summary['status']=='completed' and summary['batch_h_prediction_max_error']==0
data=run.h.setup()[0]
def write_csv(name,rows,columns):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
def split(name,index):
    rows=[{'id':str(data['rows'][i]),'group':str(data['source'][i])+'::'+str(data['groups'][i])} for i in index]
    write_csv(name,rows,['id','group'])
split('split_T.csv',np.flatnonzero(data['role']=='T'))
split('split_V.csv',np.flatnonzero(data['role']=='V'))
for ix,held in enumerate(run.inputs.HELD):
    _,v,t=run.inputs.fold(data,held)
    split(f'fold_{ix}_other_V.csv',v);split(f'fold_{ix}_held_V.csv',t)
arms=summary['cohorts']['pooled_3main']['arms']; rows=[]; ensemble=[]
for arm,record in arms.items():
    for seed,m in list(record['by_seed'].items())+[('ensemble',record['metrics'])]:
        for disease in run.inputs.TASKS:
            value=m[disease]
            entry={'model':arm,'seed':seed,'disease':disease,'AP':value['AP'],'Brier':value['Brier'],
                   'AUROC':value['AUROC'],'Rec_at_Sp95':value['Rec_at_Sp95'],'F1_at_tau_V':value['F1_at_tau_V']}
            (ensemble if seed=='ensemble' else rows).append(entry)
write_csv('verify_results.csv',rows,['model','seed','disease','AP','Brier','AUROC','Rec_at_Sp95','F1_at_tau_V'])
write_csv('verify_ensemble.csv',ensemble,['model','seed','disease','AP','Brier','AUROC','Rec_at_Sp95','F1_at_tau_V'])
value=arms['pac_pwave_riem_af_global']['metrics']['PAC']['AP']
(OUT/'verify_values.txt').write_text(f'candidate PAC AP = {value:.12f}\n')
metadata={'seeds':list(run.inputs.SEEDS),'script_sha256':hashlib.sha256((OUT/'run_batch_i.py').read_bytes()).hexdigest(),
          'data_version':'frozen development T/V; 7112 rows','run_time':datetime.now(timezone.utc).isoformat()}
(OUT/'verify_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
spec={'logs':['run_batch_i.log'],'success_patterns':['BATCH_I_FULL_COMPLETE'],'splits':{'train':'split_T.csv','validation':'split_V.csv'},
      'id_column':'id','group_column':'group','metadata':'verify_metadata.json','results_table':'verify_results.csv',
      'models':list(run.ARMS),'metrics':['AP','Brier','AUROC','Rec_at_Sp95','F1_at_tau_V'],
      'results_dir':'.','min_seeds':6,'report':'verify_values.txt',
      'crosschecks':[{'report':'verify_values.txt','regex':r'candidate PAC AP = ([0-9.]+)','csv':'verify_ensemble.csv',
                      'where':{'model':'pac_pwave_riem_af_global','seed':'ensemble','disease':'PAC'},'column':'AP','tolerance':1e-10}]}
(OUT/'verify_spec.json').write_text(json.dumps(spec,indent=2)+'\n')
for ix in range(len(run.inputs.HELD)):
    other=dict(spec);other['splits']={'validation':f'fold_{ix}_other_V.csv','held_validation':f'fold_{ix}_held_V.csv'}
    (OUT/f'verify_spec_fold_{ix}.json').write_text(json.dumps(other,indent=2)+'\n')
print('VERIFY_INPUTS_COMPLETE',flush=True)
