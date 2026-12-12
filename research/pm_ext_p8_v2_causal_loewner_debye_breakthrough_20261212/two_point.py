"""Two-point full-wave indistinguishability in a weak, spatially varying Debye medium."""
import json
from time import perf_counter,process_time
import numpy as np
from scipy.special import ndtr,ndtri
from b_replay import CPU128, compute, full_load
from b_model import contract, BASE, FREQ, RUN, debye
from score_b import OUT, FIELDS, write, up
DIR=RUN/'checks'/'paired'
BG=np.array([BASE,0.,0.])[:,None,None,None]
T=np.array([3.116,1.592,.05])[:,None,None,None]
SHIFT=np.array([-.57312,.6368,-.020])[:,None,None,None]
SETS={'uniform':0,'two_voxel':2,'one_voxel':1}
def construct(v):
    signs={}
    for label,n in SETS.items():
        signs[label]=(-1.)**(np.indices((16,)*3)//n).sum(axis=0) if n else np.ones((16,)*3)
    y={}
    for label,sign in signs.items():
        for s,side in ((1,'plus'),(-1,'minus')):
            x=BG+v['fraction32']*(T-BG+s*up(sign)*SHIFT)
            coarse=BG+v['fraction16']*(T-BG+s*sign*SHIFT)
            assert np.min(x[0])>=1. and np.min(x[1:])>=0
            np.testing.assert_allclose(x.reshape(3,16,2,16,2,16,2).mean(axis=(2,4,6)),coarse,atol=1e-12)
            y[label,side]=(x,coarse)
    np.testing.assert_allclose(v['theta32'],BG+v['fraction32']*(T-BG),atol=1.e-12)
    return y

def solve(v,y):
    DIR.mkdir(parents=True,exist_ok=True)
    t,c=perf_counter(),process_time()
    jobs=0
    for i,f in enumerate(FREQ):
        fixture=None
        for (label,side),(x,_) in y.items():
            path=DIR/f'{label}_{side}_{i}.npz'
            if path.exists():continue
            if fixture is None:fixture=CPU128(32,f)
            eps=debye(x,f)
            s,_,_,a=compute(fixture,eps,v['real_gamma'][i])
            contract.write_npz(path,s=s,audit=json.dumps(a))
            print(i,f,label,side,round(a['wall_s'],3),a['max_original_residual'],flush=True)
            jobs+=1
        del fixture
    if jobs:
        with (DIR/'runs.jsonl').open('a') as z:
            z.write(json.dumps(dict(jobs=jobs,wall_s=perf_counter()-t,cpu_s=process_time()-c))+'\n')

def score(v,y):
    summary=[];audit=[];geometry=[];dist=[]
    t,c=perf_counter(),process_time()
    for label in SETS:
        responses=[]
        for side in ('plus','minus'):
            vals={'coded':[],'h1':[],'h2':[],'h12':[]}
            for i,f in enumerate(FREQ):
                with np.load(DIR/f'{label}_{side}_{i}.npz') as z:
                    s=z['s'];a=json.loads(z['audit'].item())
                assert abs(f-a['frequency'])<1.e-12 and a['max_original_residual']<=3.e-6
                w,h,gap=full_load(s,v['real_gamma'][i])
                vals['coded' if i<6 else 'h2'].append(contract.take_upper(w))
                vals['h1' if i<6 else 'h12'].append(h.ravel())
                audit.append(dict(pattern=label,side=side,index=i,f=f,residual=a['max_original_residual'],
                    wall_s=a['wall_s'],cpu_s=a['cpu_s'],max_coded_norm=a['max_coded_norm'],load_gap=gap,
                    max_gamma=a['max_gamma'],rhs=a['ledger']['forward_solve_rhs']))
            responses.append(vals)
        for n,slot in ((16,1),(32,0)):
            u=y[label,'plus'][slot]-BG;z=y[label,'minus'][slot]-BG
            for j,f in enumerate(FIELDS):
                gap=np.linalg.norm(u[j]-z[j]);a=np.linalg.norm(u[j]);b=np.linalg.norm(z[j])
                ratio=gap/(a+b)
                geometry.append(dict(pattern=label,n=n,field=f,difference=gap,norm_plus=a,norm_minus=b,
                                     radius=ratio,disjoint_30=int(ratio>.3)))
                if j:assert ratio>.30
        group={}
        for g in ('coded','h1','h2','h12'):
            sd=float(v[g+'_sigma_70'])
            e=(np.stack(responses[0][g])-np.stack(responses[1][g]))/sd
            group[g]=e.ravel()
            assert e.size==dict(coded=1440,h1=1152,h2=240,h12=192)[g]
            for i,r in enumerate(e):
                d=float(np.linalg.norm(r))
                dist.append(dict(pattern=label,block=g,frequency_ghz=FREQ[i if len(e)>1 else 6],
                                 d=d,d2=d*d,ncomplex=r.size,p_error=ndtr(-d/2.)))
        for g,vec in list(group.items())+[('all',np.concatenate(list(group.values())))]:
            d=float(np.linalg.norm(vec))
            summary.append(dict(pattern=label,block=g,ncomplex=vec.size,d=d,d2=d*d,
                        sigma_rms=d/np.sqrt(2*vec.size),binary_error=ndtr(-d/2.),
                        multiplier_at_5pct=(2*ndtri(.95)/d)**2,snr_db_at_5pct=70+20*np.log10(2*ndtri(.95)/d)))
            if g in ('coded','all'):print(label,g,'d',d,'binary_error',ndtr(-d/2.))
    write('pair_distances.csv',summary);write('pair_fields.csv',geometry)
    write('pair_frequency.csv',dist);write('pair_solves.csv',audit)
    write('pair_scoring_cost.csv',[dict(wall_s=perf_counter()-t,cpu_s=process_time()-c)])
    print(len(audit),'full solves, max residual',max(r['residual'] for r in audit))
if __name__=='__main__':
    with np.load(RUN/'vault'/'d4.npz') as a:v=dict(a)
    with np.load(RUN/'legal'/'d4.npz') as a:v['coded_sigma_70']=a['coded_sigma_70']
    y=construct(v);solve(v,y);score(v,y)
