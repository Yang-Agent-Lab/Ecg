#!/usr/bin/env python3
"""以显式规格检查科研实验；未提供的检查标记 skipped。"""
import argparse,csv,json,math,pathlib,re,sys
from datetime import datetime
BAD=re.compile(r'^(?:[+-]?(?:nan|inf(?:inity)?))$',re.I)
ERROR=re.compile(r'Traceback \(most recent call last\)|CUDA out of memory|\bKilled\b|SIGKILL|(?:exit(?:ed)?(?: code| status)?|returncode)\s*[:= ]\s*[1-9]\d*',re.I)
STRONG=re.compile(r'显著超越|确认创新|证实创新|significantly outperform',re.I)

def table(path):
    p=pathlib.Path(path)
    if p.suffix.lower()=='.json':
        obj=json.loads(p.read_text(encoding='utf-8'))
        if isinstance(obj,list): return obj
        if 'per_seed_results' in obj:
            return [dict(model=model,seed=seed,**arm.get('full',{})) for seed,entry in obj['per_seed_results'].items() for model,arm in entry.get('arms',{}).items()]
        return obj.get('rows',[])
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f,delimiter='\t' if p.suffix.lower()=='.tsv' else ','))

def run(spec,base=pathlib.Path('.')):
    c={f'R{i}':{'status':'skipped','details':[]} for i in range(1,9)}
    def path(x):
        p=pathlib.Path(x); return p if p.is_absolute() else base/p
    def begin(k): c[k]['status']='pass'
    def fail(k,msg): c[k]['status']='fail'; c[k]['details'].append(str(msg))
    def check(k,fn):
        begin(k)
        try: fn()
        except (OSError,ValueError,KeyError,TypeError,IndexError,json.JSONDecodeError,re.error) as e: fail(k,f'输入错误: {e}')
    if spec.get('logs') or spec.get('done_json'):
        def logs():
            if spec.get('done_json'):
                done=json.loads(path(spec['done_json']).read_text(encoding='utf-8'))
                if done.get('exit_code') != 0 or isinstance(done.get('exit_code'),bool): fail('R1','done.json exit_code 不是 0')
                status=done.get('validation',{}).get('status')
                if not status or str(status).lower().startswith('fail'): fail('R1','验证状态缺失或失败')
            for n in spec.get('logs',[]):
                t=path(n).read_text(encoding='utf-8',errors='replace'); hits=[(i,line.strip()) for i,line in enumerate(t.splitlines(),1) if ERROR.search(line)]
                for i,line in hits: fail('R1',f'{n}:{i}: {line[:200]}')
                if not hits and not any(re.search(x,t,re.I|re.M) for x in spec.get('success_patterns',[])): fail('R1',f'{n}: 未发现明确成功标记；无法确认运行正常结束')
        check('R1',logs)
    if spec.get('splits'):
        def splits():
            data={name:table(path(file)) for name,file in spec['splits'].items()}; key=spec.get('id_column','id'); group=spec.get('group_column')
            for name,rows in data.items():
                if not rows: fail('R2',f'{name} 切分为空')
                for i,row in enumerate(rows,1):
                    for col in [key]+([group] if group else []):
                        if col not in row or str(row[col]).strip()=='': fail('R2',f'{name} 第 {i} 行缺少 {col}')
            names=list(data)
            for i,a in enumerate(names):
                for b in names[i+1:]:
                    for col in [key]+([group] if group else []):
                        overlap={str(r.get(col,'')) for r in data[a]} & {str(r.get(col,'')) for r in data[b]}; overlap.discard('')
                        if overlap: fail('R2',f'{a}/{b} {col} 重叠 {len(overlap)} 个: {sorted(overlap)[:5]}')
            col=spec.get('time_column')
            if col:
                def parse(v):
                    try: return float(v)
                    except ValueError: return datetime.fromisoformat(v.replace('Z','+00:00')).timestamp()
                train=[parse(str(r[col])) for r in data['train']]; test=[parse(str(r[col])) for name,rows in data.items() if name in ('test','val','validation') for r in rows]
                if not train or not test: fail('R2','时序检查需要非空 train 和 test/validation')
                elif max(train)>=min(test): fail('R2','时间泄漏：训练集最大时间不早于验证/测试集最小时间')
        check('R2',splits)
    if spec.get('metadata'):
        def meta():
            m={}
            sources=spec['metadata'] if isinstance(spec['metadata'],list) else [spec['metadata']]
            for source in sources: m.update(json.loads(path(source).read_text(encoding='utf-8')))
            for label,keys in [('种子',['seed','seeds','ckpt_sha256_by_seed_arm']),('代码版本',['git_commit','source_hash','script_sha256']),('数据版本',['data_version','data_path','source_zip_sha256']),('运行时间',['run_time','timestamp','started_at','ended_at'])]:
                if not any(k in m and m[k] not in (None,'',[],{}) for k in keys): fail('R3',f'缺少{label}: {keys}')
        check('R3',meta)
    if spec.get('results_table'):
        rows=[]
        def models():
            rows.extend(table(path(spec['results_table']))); col=spec.get('model_column','model')
            if not rows: fail('R4','结果表为空')
            if not spec.get('models'): fail('R4','未声明必跑模型，无法核查完整性')
            for m in spec.get('models',[]):
                if not any(str(r.get(col,''))==m and any(str(v).strip() and not BAD.fullmatch(str(v).strip()) for k,v in r.items() if k!=col) for r in rows): fail('R4',f'缺少有效模型结果: {m}')
        check('R4',models)
        def metrics():
            cols=spec.get('metrics',[])
            if not cols: fail('R5','未声明核心指标')
            if not rows: fail('R5','结果表为空')
            for i,row in enumerate(rows,1):
                for col in cols:
                    v=row.get(col)
                    if v is None or not str(v).strip() or BAD.fullmatch(str(v).strip()): fail('R5',f'第 {i} 行缺少有效指标 {col}')
        check('R5',metrics)
    if spec.get('results_dir'):
        def scan():
            root=path(spec['results_dir'])
            if not root.is_dir(): raise ValueError(f'结果目录不存在: {root}')
            files=[f for f in root.rglob('*') if f.is_file() and f.suffix.lower() in ('.csv','.tsv','.json')]
            if not files: fail('R6','未找到 CSV/TSV/JSON')
            def walk(obj,loc):
                if isinstance(obj,dict):
                    for k,v in obj.items(): walk(v,loc+'.'+str(k))
                elif isinstance(obj,list):
                    for i,v in enumerate(obj): walk(v,loc+f'[{i}]')
                elif (isinstance(obj,float) and not math.isfinite(obj)) or (isinstance(obj,str) and BAD.fullmatch(obj.strip())): fail('R6',f'{loc}: {obj}')
            for f in files:
                if not f.stat().st_size: fail('R6',f'{f}: 空文件'); continue
                if f.suffix.lower()=='.json':
                    obj=json.loads(f.read_text(encoding='utf-8'))
                    if obj in ([],{}): fail('R6',f'{f}: 空数据')
                    walk(obj,str(f))
                else:
                    rows=table(f)
                    if not rows: fail('R6',f'{f}: 空表')
                    for i,row in enumerate(rows,2):
                        for k,v in row.items():
                            if v is not None and BAD.fullmatch(str(v).strip()): fail('R6',f'{f}:{i}:{k}: {v}')
        check('R6',scan)
    if spec.get('results_table'):
        def seeds():
            col=spec.get('seed_column','seed'); seeds={str(r[col]) for r in rows if r.get(col) not in (None,'')}
            if not seeds: fail('R7','结果中没有记录随机种子'); return
            c['R7']['details'].append(f'记录 {len(seeds)} 个种子: {sorted(seeds)}')
            if len(seeds)<spec.get('min_seeds',1): fail('R7',f'种子数少于要求 {spec["min_seeds"]}')
            if len(seeds)==1 and spec.get('report') and STRONG.search(path(spec['report']).read_text(encoding='utf-8')): fail('R7','单种子汇报含强断言')
        check('R7',seeds)
    if spec.get('crosschecks'):
        def cross():
            for item in spec['crosschecks']:
                text=path(item.get('report',spec.get('report',''))).read_text(encoding='utf-8'); m=re.search(item['regex'],text)
                if not m: fail('R8',f'未找到报告正则: {item["regex"]}'); continue
                data=table(path(item['csv'])); selected=[r for r in data if all(str(r.get(k,''))==str(v) for k,v in item.get('where',{}).items())]
                if len(selected)!=1: fail('R8',f'底表匹配到 {len(selected)} 行，要求恰好一行'); continue
                expected=float(selected[0][item['column']]); actual=float(m.group(item.get('group',1)))
                if not math.isfinite(actual) or not math.isfinite(expected) or abs(actual-expected)>item.get('tolerance',0): fail('R8',f'{item["regex"]}: 报告 {actual}，底表 {expected}')
        check('R8',cross)
    return c

def main():
    p=argparse.ArgumentParser(); p.add_argument('--spec'); p.add_argument('--results-dir'); p.add_argument('--json',dest='json_path',nargs='?',const='-'); a=p.parse_args()
    try:
        if not a.spec and not a.results_dir: p.error('请提供 --spec 或 --results-dir')
        sp=pathlib.Path(a.spec).resolve() if a.spec else None; spec=json.loads(sp.read_text()) if sp else {}; base=sp.parent if sp else pathlib.Path.cwd()
        if a.results_dir: spec['results_dir']=str(pathlib.Path(a.results_dir).resolve())
        checks=run(spec,base)
    except (OSError,ValueError,TypeError) as e: checks={'input':{'status':'fail','details':[str(e)]}}
    result={'checks':checks,'success':not any(v['status']=='fail' for v in checks.values())}
    if a.json_path:
        data=json.dumps(result,ensure_ascii=False,indent=2)
        if a.json_path=='-': print(data)
        else: pathlib.Path(a.json_path).write_text(data+'\n')
    if a.json_path!='-':
        for k,v in checks.items(): print(f'{k} {v["status"].upper()}: '+('；'.join(v['details']) or ('未提供检查输入' if v['status']=='skipped' else '未发现问题')))
    return 0 if result['success'] else 1
if __name__=='__main__': sys.exit(main())
