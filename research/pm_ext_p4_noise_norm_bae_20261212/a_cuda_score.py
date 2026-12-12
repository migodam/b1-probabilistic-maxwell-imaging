"""Compare the independently reconstructed 18x16 terminal maps with the sealed P4 endpoints."""
from a_score import verify,WORK,write,read,OUT,store,prefix,ARMS,paths
from a_metric import setup
from contract import coded,held_probe_response
import numpy as np
def rms(x):return np.sqrt(np.mean(np.abs(x)**2))
def triu(x):return x[...,*np.triu_indices(x.shape[-1])]
def main():
    verify()
    refs=read(OUT/'a_endpoints.csv')
    rows=[];totals=[]
    for n in (16,12):
        _,g,_=setup(n)
        with np.load(WORK/'cuda'/f'audit{n}.npz') as a:
            z=dict(a)
        exp={f'{prefix(k,t,v)}_{m}':(t,v,m) for k,t,v in paths() if k==n for m in ARMS}
        assert set(exp)==set(z['keys']) and len(exp)==len(z['keys'])==36
        assert z['S'].shape==(36,5,18,16) and np.isfinite(z['S']).all()
        assert np.max(z['defect'])<1.e-8
        totals.append(dict(n=n,**{k:z[k].item() for k in ('device','cuda','torch','numpy','mem_before','peak_bytes','setup','wall_session')},
            max_original_residual=np.max(z['defect']),max_stencil_rounding=np.max(z['stencil_relative_rounding']),
            allocated_gpu_seconds=z['device_s'].sum(),wall_solutions=z['wall'].sum(),
            cpu_solutions=z['cpu'].sum(),green_rhs=int(z['rhs'].sum())))
        for j,key in enumerate(z['keys']):
            t,v,m=exp[key]
            base=next(r for r in refs if (r['n'],r['target'],r['view'],r['arm'])==(str(n),t,v,m))
            S=z['S'][j]
            h1=np.stack([held_probe_response(a,b) for a,b in zip(S[:4],g)])
            h2=coded(S[-1,:16],g[-1])
            with np.load(WORK/'a'/f'{key}.npz') as p:
                s0=p['fit_s'];diff=S[:4,:16]-s0
                row=dict(n=n,target=t,view=v,arm=m,rhs=int(z['rhs'][j].sum()),
                   wall_s=float(z['wall'][j]),gpu_s=z['device_s'][j].sum(),defect=z['defect'][j].max(),
                   train_s_relative=rms(diff)/rms(s0),train_s_max=np.abs(diff).max())
                with np.load(store(n)/'vault'/f'{t}.npz') as r:
                    for h,hv in (('h1',h1),('h2',h2)):
                        compute=lambda x:rms(triu(x) if h=='h2' else x)/(np.sqrt(2)*float(r[h+'_sigma_70']))
                        row[h+'_rms_change']=compute(hv-p[h])
                        row[h+'_fp64']=compute(hv-r[h+'_70'])
                        row[h+'_score_change']=row[h+'_fp64']-float(base[h+'_sigma'])
                        assert abs(row[h+'_score_change'])<=row[h+'_rms_change']+1.e-9
            rows.append(row)
    write('a_cuda.csv',rows)
    write('a_cuda_cost.csv',totals)
    summary=[]
    for n in (16,12):
        for v in ('ideal','coded'):
            block=[r for r in rows if r['n']==n and r['view']==v and r['arm']=='BAE']
            held=[r for r in refs if int(r['n'])==n and r['view']==v]
            def group(arm,k):
                return np.median([float(r[k]) for r in held if r['arm']==arm])
            gate=group('BAE','rel_l2')<group('v8_full','rel_l2')
            record=dict(n=n,view=v)
            for k in ('h1','h2'):
                fp=np.median([r[k+'_fp64'] for r in block])
                record[k+'_original']=group('BAE',k+'_sigma')
                record[k+'_fp64']=fp
                record[k+'_vs_v8']=fp-group('v8_full',k+'_sigma')
                gate=gate and record[k+'_vs_v8']<=0
            summary.append(dict(**record,gate_unchanged_material=int(gate)))
    write('a_cuda_summary.csv',summary)
    print('T4 field resolution',len(rows),'cases, 360 solves')
    for r in totals:
        group=[row for row in rows if row['n']==r['n']]
        print(r['n'],r['device'],r['max_original_residual'],*[max(abs(w[k]) for w in group)
              for k in ('train_s_relative','h1_rms_change','h2_rms_change','h1_score_change','h2_score_change')])
if __name__=='__main__':main()
