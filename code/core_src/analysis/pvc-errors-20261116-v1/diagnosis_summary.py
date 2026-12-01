import json
import csv
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
D=ROOT/'reports/analysis/pvc-errors-20261116-v1'

def current_path(original):
    original = str(original)
    with (ROOT/'docs/path-mapping.tsv').open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle, delimiter='\t'):
            source, target = row['original_path'], row['current_path']
            if source.endswith('/**'):
                prefix = source[:-3]
                if original == prefix or original.startswith(prefix + '/'):
                    return ROOT / (target[:-3] + original[len(prefix):])
            elif original == source:
                return ROOT / target
    return ROOT / original
r=pd.read_csv(D/'positive_rank.csv'); n=pd.read_csv(D/'negative_rank.csv'); m=pd.read_csv(D/'metrics.csv'); h=pd.read_csv(D/'epoch_history.csv'); comp=pd.read_csv(D/'error_comparisons.csv')
rec=pd.read_csv(ROOT/'experiments/pvc-ten-model-comparison-20261115-v1/frozen-input-v2/records.csv').set_index('cache_key')
manifest=json.loads((D/'input_manifest.json').read_text())
models=list(r.model.unique()); ap=r.pivot(index='cache_key',columns='model',values='AP_contribution'); base=ap['inception']; ranking=r.pivot(index='cache_key',columns='model',values='rank_min')
ap_rows=[]; concentration=[]; ranks=[]; training=[]; errors=[]
for model in models:
    delta=ap[model]-base
    apv=m[(m.model==model)&(m.split=='V')].AP.iloc[0]; apbase=m[(m.model=='inception')&(m.split=='V')].AP.iloc[0]
    assert np.isclose(delta.sum(),apv-apbase,atol=1e-12)
    ap_rows.append(dict(model=model,improved=int((delta>1e-14).sum()),worsened=int((delta< -1e-14).sum()),unchanged=int((delta.abs()<=1e-14).sum()),positive_gain_pp=100*delta[delta>1e-14].sum(),negative_loss_pp=100*delta[delta< -1e-14].sum(),net_delta_pp=100*delta.sum(),metric_delta_pp=100*(apv-apbase)))
    rp=r[r.model==model]; neg=n[n.model==model]; strict=int(neg.positive_strictly_behind.sum()); tied=int(neg.positive_tied.sum()); credit=neg.positive_strictly_behind+neg.positive_tied/2; total=credit.sum()
    ranks.append(dict(model=model,positive_rank_min_gt28=int((rp.rank_min>28).sum()),positive_rank_min_gt50=int((rp.rank_min>50).sum()),positive_tie_cross_28=int(((rp.rank_min<=28)&(rp.rank_max>28)).sum()),positive_tie_cross_50=int(((rp.rank_min<=50)&(rp.rank_max>50)).sum()),negative_strictly_ahead_any_positive=int((neg.positive_strictly_behind>0).sum()),strict_inverted_pairs=strict,tied_pairs=tied,pair_error_credit=float(total),top3_negative_pair_share=float(credit.nlargest(3).sum()/total) if total else None,top5_negative_pair_share=float(credit.nlargest(5).sum()/total) if total else None))
    t=m[(m.model==model)&(m.split=='T')].iloc[0]; v=m[(m.model==model)&(m.split=='V')].iloc[0]; hist=h[h.model==model]; best=hist[hist.epoch==v.best_epoch].iloc[0]; last=hist.iloc[-1]
    training.append(dict(model=model,train_AP=t.AP,validation_AP=v.AP,train_minus_validation_AP_pp=100*(t.AP-v.AP),best_epoch=int(v.best_epoch),last_epoch=int(v.epochs),best_val_AP=best.val_ap,last_val_AP=last.val_ap,best_to_last_val_AP_pp=100*(last.val_ap-best.val_ap),best_epoch_train_loss=best.train_loss,last_epoch_train_loss=last.train_loss,train_loss_change=last.train_loss-best.train_loss))
for ref in ['inception','mamba']:
    losses=1/28-ap[ref]; assert np.isclose(losses.sum(),1-m[(m.model==ref)&(m.split=='V')].AP.iloc[0],atol=1e-12)
    for k in [3,5]:
        chosen=losses.nlargest(k); across=ranking.loc[chosen.index]
        concentration.append(dict(reference=ref,worst_positive_count=k,share_of_AP_loss=float(chosen.sum()/losses.sum()),ranks_gt28_across_10_models=int((across>28).sum().sum()),ranks_gt50_across_10_models=int((across>50).sum().sum()),rank_observations=int(across.size),per_model_rank_gt28={c:int((across[c]>28).sum()) for c in models},per_model_rank_gt50={c:int((across[c]>50).sum()) for c in models}))
# Frozen model predictions are read only, no inference.
paths={}
for f in manifest['files']:
    p=f['path']
    if p.endswith('/predictions_V.csv'):
        d=Path(p).parent.name; key={'inception_alternate':'inception','mamba_default':'mamba'}.get(d,d); paths[key]=current_path(p)
assert set(paths)==set(models)
error_sets={}; byclass=[]
for model in models:
    p=pd.read_csv(paths[model]).set_index('cache_key'); fp=set(p.index[(p.label==0)&(p.score>=.5)]); fn=set(p.index[(p.label==1)&(p.score<.5)]); error_sets[model]={'FP':fp,'FN':fn}
    for kind,s in [('FP',fp),('FN',fn),('any',fp|fn)]:
        errors.append(dict(model=model,kind=kind,records=len(s),patient_groups=int(rec.loc[list(s),'patient_group'].nunique()) if s else 0,d_raw_median=float(rec.loc[list(s),'d_raw'].median()) if s else None))
    for label in [0,1]:
        keys=p.index[p.label==label]; byclass.append(dict(model=model,label=label,records=len(keys),d_raw_median=float(rec.loc[keys,'d_raw'].median())))
common=[]
for kind in ['FP','FN']:
    a=error_sets['inception'][kind]; b=error_sets['mamba'][kind]
    common.append(dict(error=kind,inception=len(a),mamba=len(b),intersection=len(a&b),inception_only=len(a-b),mamba_only=len(b-a),common_all_10=len(set.intersection(*(error_sets[x][kind] for x in models)))))
out={'notes':['Single-seed V selected development results; no independent confirmation.','AP loss = sum of 1/28 minus tie-aware AP contribution per positive; no deletion or counterfactual AP.','rank_min strictly greater than k means all tied positions are beyond k; tie crossings reported separately.','pair error credit counts strict inversions as 1 and ties as 0.5; not AP decomposition.','d_raw is frozen original field; mask semantics unknown, no causal interpretation.','T is training and V used for selection; their difference does not prove overfitting.'], 'ap_contribution_changes':ap_rows,'worst_positive_concentration':concentration,'ranking_and_negative_concentration':ranks,'threshold_error_groups':errors,'reference_error_overlap':common,'train_validation_and_history':training,'d_raw_class_medians':byclass}
(D/'diagnosis_summary.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
for key in ['ap_contribution_changes','ranking_and_negative_concentration','threshold_error_groups','reference_error_overlap','train_validation_and_history']:
    pd.DataFrame(out[key]).to_csv(D/('diagnosis_'+key+'.csv'),index=False)
print('diagnosis summary written; AP contribution, AP loss and input model coverage checks passed')
