"""Separate scoring for preregistered supplements. Both seals required."""
import itertools
from time import perf_counter,process_time
from scipy.optimize import lsq_linear
from score_b import *
from b_model import cole_cole
CONE=RUN/'cone'
ATOM=np.array([[-15,1.5,.035],[0.,40.,.55],[8.,44.,1.32]]).T
AXES=[(13,0),(10,.05),(14,0)]
Z=np.array([[cole_cole(inc,f,t*1e-12,a) for inc,(t,a) in zip(ATOM.T,AXES)] for f in FREQ])
HIGH=np.array([1.,1.5,1.5])
def project(eps,check=False):
    u=(eps[:6]-BASE).reshape(6,-1)
    A=np.r_[Z[:6].real,Z[:6].imag]
    Y=np.r_[u.real,u.imag]
    x=np.zeros((3,Y.shape[1]))
    cost=np.sum(Y**2,axis=0)
    for face in itertools.product((-1,0,1),repeat=3):
        free=np.array(face)==0
        cand=np.where(np.array(face)==1,HIGH,0.)[:,None]+np.zeros_like(x)
        if free.any():cand[free]=np.linalg.pinv(A[:,free])@(Y-A@cand)
        # Every face gives a feasible incumbent, and one face contains the optimum.
        cand=np.clip(cand,0,HIGH[:,None])
        s=np.sum((Y-A@cand)**2,axis=0)
        mask=s<cost
        x[:,mask]=cand[:,mask];cost[mask]=s[mask]
    if check:
        for j in np.argsort(np.sum(Y**2,axis=0))[-1::-max(1,Y.shape[1]//32)]:
            sol=lsq_linear(A,Y[:,j],bounds=(np.zeros(3),HIGH),method='bvls',tol=1e-13)
            np.testing.assert_allclose(sol.x,x[:,j],atol=1e-8)
    theta=ATOM@x;theta[0]+=BASE
    shape=eps.shape[1:]
    return theta.reshape(3,*shape),(BASE+Z@x).reshape(7,*shape),x.reshape(3,*shape)
def main(ready):
    start,cpu=perf_counter(),process_time()
    for path,methods in [(CONE,['cone_JTV']),(RUN,METHODS)]:
        seal=json.loads((path/'sealed.json').read_text())
        assert seal['complete'] and all((path/'predictions'/f'{c}_{m}.npz').is_file() for c in CASES for m in methods)
    if not (OUT/'b_scores.csv').exists():raise RuntimeError('Run score_b.py first')
    wave,params,freq,readout,wins=[],[],[],[],[]
    baseline=read(OUT/'b_scores.csv')
    for case in CASES:
        with np.load(RUN/'vault'/f'{case}.npz') as h:v=dict(h)
        with np.load(RUN/'legal'/f'{case}.npz') as h:v.update(dict(h))
        sd=float(v['coded_sigma_70'])*np.sqrt(2.)
        for m in (*METHODS,'cone_JTV','truth_projection'):
            if m=='truth_projection':eps=v['eps16']
            else:
                base=CONE if m=='cone_JTV' else RUN
                with np.load(base/'predictions'/f'{case}_{m}.npz') as h:z=dict(h)
                eps=z['eps']
                row={'case':case,'method':m}
                def measure(g,arr):
                    return wave_metrics(g,arr,v[g+'_70'],v[g+'_clean'],v[g+'_blank'],float(v[g+'_sigma_70']))
                for g in ('h1','h2','h12'):row.update(measure(g,z[g]))
                if m=='cone_JTV':
                    row.update(material(eps,v));row.update(costs(base,case,m))
                    row.update(train_sigma=rms(upper_triangle(z['coded']-v['coded_70']))/sd,
                               train_clean_sigma=rms(upper_triangle(z['coded']-v['coded_clean']))/sd)
                    wave.append(row);freq.extend(freq_metrics(case,m,z,v,sd))
                if ready:
                    with np.load(RUN/'readout'/f'{case}_{m}.npz') as h:
                        r=dict(case=case,method=m)
                        for g in ('h2','h12'):
                            a=measure(g,h[g])
                            r.update(a)
                            for k in ('_sigma','_clean_sigma'):
                                r['native_'+g+k]=row[g+k]; r['ratio_'+g+k]=a[g+k]/row[g+k]
                        readout.append(r)
            if m in ('const','ind','cone_JTV','truth_projection'):
                theta,re,x=project(eps,True)
                if m=='cone_JTV':
                    np.testing.assert_allclose(theta,z['theta'],atol=1e-8)
                    np.testing.assert_allclose(re,eps,atol=1e-8)
                    np.testing.assert_allclose(x,z['weights'],atol=1e-8)
                cost=dict(project_six_rmse=rms(re[:6]-eps[:6]),project_out_rmse=rms(re[6]-eps[6]))
                params.extend(param_row(case,m,'cone',theta,v,cost))
        for rival,opp in [('const',['const']),('ind',['ind']),('both',['ind','const'])]:
            def beats(src,col,field=None):
                values={q['method']:float(q[col]) for q in src if q['case']==case and q.get('field')==field}
                return int(values['cone_JTV']<min(values[k] for k in opp))
            w={g:beats(baseline+wave,g+'_sigma') for g in ['h1','h2']}
            p={f:beats(params,'rel16',f) for f in FIELDS}
            wins.append(dict(case=case,method='cone_JTV',rival=rival,**w,**p,double=int(all(w.values())),
                three=int(all(p.values())),joint=int(all(w.values()) and all(p.values())),
                abs30=int(max(q['rel16'] for q in params if q['case']==case and q['method']=='cone_JTV')<.3),
                mat16=beats(baseline+wave,'mat16')))
    for k,rows in [('scores',wave),('frequency',freq),('parameters',params),('wins',wins)]:write('cone_'+k+'.csv',rows)
    if ready:write('b_readout.csv',readout)
    write('cone_cost.csv',[dict(wall_s=perf_counter()-start,cpu_s=process_time()-cpu,readout=ready)])
    print('Cone medians',[(k,np.median([r[k] for r in wave])) for k in ['h1_sigma','h2_sigma','h12_sigma','mat16']])
    print('Both rivals',[(k,sum(q[k] for q in wins if q['rival']=='both')) for k in ['double','three','joint','abs30']])
def selftest():
    assert np.linalg.matrix_rank(ATOM)==3
    y=np.random.default_rng(31).uniform(-1,1.7,(3,163))
    project(BASE+Z@y,True)
    x=np.clip(y,0,HIGH[:,None])
    np.testing.assert_allclose(project(BASE+Z@x,True)[2],x,atol=1e-9)
    print('det =',np.linalg.det(ATOM),'cond =',np.linalg.cond(np.r_[Z[:6].real,Z[:6].imag])**2)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--test',action='store_true')
    cli.add_argument('--readout',action='store_true')
    opt=cli.parse_args()
    if opt.test:selftest()
    else:main(opt.readout)
