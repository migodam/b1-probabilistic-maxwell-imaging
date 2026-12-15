"""Compute work sums by stage, counting only one copy per stored endpoint.
An interrupted task and unmeasured overhead cannot be reconstructed from this table.
"""
from common_b import *
def record():
    records=[]
    def add(stage,rows,tm='sec',cpu='cpu',mem='MiB',setup=False):
        if not rows:return
        wall=sum(float(q[tm])+(float(q.get('setup',0)) if setup else 0) for q in rows)
        cp=sum(float(q[cpu])+(float(q.get('setup_cpu',0)) if setup else 0) for q in rows) if cpu else ''
        ram=max(float(q[mem]) for q in rows) if mem else ''
        records.append(dict(stage=stage,n=len(rows),wall=wall,cpu=cp,peakMiB=ram))
    def files(pattern):
        rows=[]
        for p in sorted(OUT.glob(pattern)):
            with np.load(p) as f:rows.append({k:float(f[k]) for k in ('sec','cpu','MiB','setup','setup_cpu') if k in f.files})
        return rows
    for k in ['pool','trials','assembly','recheck','legacy','literal/test','tcm','robust','starts/calibration','starts/diagnosis_time']:
        add(k,csvread(OUT/(k+'.csv')))
    add('fast_matrix',csvread(OUT/'assembly.csv'),'fast_s','fast_cpu',None)
    add('rescue',[read(OUT/'rescue/result.json')])
    add('witness',[read(OUT/'joint/cost.json')])
    add('forward16',files('waves/*/*.npz'))
    add('assembly8',files('stress/*/*/??.npz'))
    add('cross_calibration',[q for q in files('cross/*.npz') if q])
    add('lots16',files('transfer/waves/*/??.npz'))
    for k in ['','cross/','starts/','transfer/']:
        for folder in ('fits','long' if k else 'continuations'):
            add((k or 'primary/')+folder,files(k+folder+'/*/*/??.npz'),setup=True)
        rows=[]
        for tag in ['samples','continued']:
            p=OUT/(k+tag+'.csv')
            if not p.is_file():continue
            for r in csvread(p):
                if tag=='samples' and k:
                    allowed={'cross/':['S'],'starts/':['sphere'],'transfer/':['S','E']}[k]
                    if r['arm'].split('_')[-1] not in allowed:continue
                rows.append(r)
        add((k or 'primary/')+'score',rows,'score_sec',None,None)
    d.table(OUT/'costs.csv',records)
    print(*[round(sum(r[k] or 0 for r in records),2) for k in ['wall','cpu']],max(r['peakMiB'] or 0 for r in records))
    p=OUT/'overlap.csv'
    if p.exists():
        for q in csvread(p):
            n,k,j,*args=q['key'].split()
            if q['stage']=='fit':f=OUT/'fits'/n/k/f'{int(j):02d}.npz'
            elif q['stage']=='forward':f=OUT/'waves'/k/f'{n}_{j}.npz'
            else:f=OUT/'stress'/k/n/f'{int(j):02d}.npz'
            a=np.load(f)
            if abs(float(q['wall'])-float(a['sec']))>.02:print('extra',q)
if __name__=='__main__':record()
