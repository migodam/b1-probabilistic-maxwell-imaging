"""Post-seal, independent reduction of raw arrays. Uses no fitting or scoring module."""
import argparse, csv, json
from pathlib import Path
from collections import defaultdict
import numpy as np
H=Path(__file__).resolve().parent
R=H.parents[1]/'.artifacts'
T=R/H.name
D=R/'port_maxwell_highres_3d_benchmark_20261211'
def read(path):
    with (H/path).open() as stream:return list(csv.DictReader(stream))
def raw(path):
    with np.load(path,allow_pickle=False) as fp:return dict(fp)
def upper(z):
    i,j=np.triu_indices(z.shape[-1])
    return z[...,i,j]
def rms(z):
    return np.sqrt(np.mean(z.real**2+z.imag**2))
def relative(z,t):return rms(z-t)/rms(t)
def load(s, gamma):
    # Solve for the outgoing passive waves, then reflect into the active ports.
    a=[0,4,8,12];b=[k for k in range(16) if k not in a]
    aa,ab,ba,bb=(s[np.ix_(u,v)] for u in (a,b) for v in (a,b))
    p=np.linalg.solve(np.eye(12)-bb*gamma[:,None,:],np.broadcast_to(ba,(len(gamma),12,4)))
    return aa+ab@(gamma[:,:,None]*p)
def project(s,g):return np.stack([load(a,b) for a,b in zip(s,g)])
def assess(title,rows,errors,limit=1.e-8):
    peak={k:float(max(v)) for k,v in errors.items()}
    assert peak and all(np.isfinite(v) and v<limit for v in peak.values()),peak
    return {'rows':len(rows),'max_abs_difference':peak}
def check(err,row,**values):
    for name,val in values.items():
        diff=abs(float(val)-float(row[name]))
        if not np.isfinite(diff):raise ValueError((row,name,val))
        err[name].append(diff)
def a():
    assert json.loads((T/'a/seal.json').read_text())['count']==72
    rows=read('results/a_endpoints.csv')
    assert len(rows)==len({(r['n'],r['target'],r['view'],r['arm']) for r in rows})==120
    err=defaultdict(list)
    for r in rows:
        n,t,v,m=int(r['n']),r['target'],r['view'],r['arm']
        base=D/('' if n==12 else 'mps_16x32')
        tr=raw(base/'vault'/f'{t}.npz')
        if m.startswith('v8_'):
            arm={'ideal':'ideal_full_array','coded':'pm_one_stage'}[v]
            with np.load(base/'predictions'/f'{t}_70_{arm}.npz') as p:
                ar={k:p[k][int(m=='v8_full')] for k in ('x','h1','h2')}
        else:
            ar=raw(T/'a'/f'n{n}_{t}_{v}_{m}.npz')
            g=raw(base/'legal/design.npz')['gamma']
            s=ar['fit_s']
            w=s if v=='ideal' else project(s,g)
            data=raw(base/'legal'/f'{t}.npz')
            check(err,r,train_rms=rms(upper(w-data[v+'_70']))/(np.sqrt(2)*data[v+'_sigma_70']))
        x=ar['x']
        fine=np.kron(x,np.ones((2,2,2)))
        check(err,r,rel_l2=relative(x,tr['x_projected']),fine_rel_l2=relative(fine,tr['x_fine']))
        for k in ('h1','h2'):
            delta=ar[k]-tr[k+'_70']
            check(err,r,**{k+'_sigma':rms(upper(delta) if k=='h2' else delta)/(np.sqrt(2)*tr[k+'_sigma_70'])})
    assert len(err['train_rms'])==72
    return assess('A',rows,err)
def b():
    assert (T/'b/b_seal.json').is_file()
    p=raw(H/'b/b_arrays.npz'); keys=list(p['key'])
    rows=read('b/b_objects.csv')
    assert len(rows)==168 and len(set(r['key'] for r in rows))==len(keys)
    err=defaultdict(list)
    for r in rows:
        j=keys.index(r['key']);i=int(r['i']);x=p['x'][j]
        check(err,r,rel_l2=relative(x,p['truth'][i]),fine_rel_l2=relative(np.kron(x,np.ones((2,2,2))),p['truth_fine'][i]),
              h1_noisy_sigma=rms(p['h1'][j]-p['h1_raw'][i])/p['holdout_sigma'],
              h2_noisy_sigma=rms(upper(p['h2'][j]-p['h2_raw'][i]))/p['holdout_sigma'])
    return assess('B',rows,err)
def codes():
    root=T/'c_codes'
    methods=json.loads((root/'sealed.json').read_text())['methods']
    rows=read('c_codes/per_object.csv')
    assert len(rows)==len({(r['index'],r['method']) for r in rows})==588
    err=defaultdict(list)
    g=raw(root/'legal/design.npz')['new_gamma']
    for i in range(84):
        fname=f'{i:03d}.npz'
        p=raw(root/'predictions'/fname);t=raw(root/'offline'/fname)
        noise=float(raw(root/'legal'/fname)['sigma'])*np.sqrt(2)
        for r in (k for k in rows if int(k['index'])==i):
            j=methods.index(r['method'])
            s=p['s'][:,j]
            w=project(s,g)
            err['load_recomputed'].append(np.max(np.abs(w-p['held'][:,j])))
            check(err,r,s_relative=relative(s,t['s']),new_clean_sigma=rms(upper(w-t['held']))/noise,
                  new_noisy_sigma=rms(upper(w-t['measured']))/noise)
    return assess('codes',rows,err)
def freq():
    root=T/'c_freq'
    assert json.loads((root/'closed.json').read_text())['closed']==438
    samples=['clean','jump1','jump2','shift','thermal1','thermal2','thermal3']
    rows=read('c_freq/results/paired.csv')
    assert len(rows)==len({(r['i'],r['condition'],r['mode'],r['method']) for r in rows})==438
    err=defaultdict(list)
    def peak(a,b):return 100*np.sqrt((np.sum(abs(a)**2,axis=(-2,-1))/np.sum(abs(b)**2,axis=(-2,-1))).max())
    for i in range(6):
        t=raw(root/'vault'/f'{i}.npz')
        for j,sample in enumerate(samples):
            with np.load(root/'pred'/f'{i}_{j}.npz') as p:
                for r in (k for k in rows if int(k['i'])==i and k['condition']==sample):
                    key=r['mode']+'_'+r['method']
                    check(err,r,q_worst_pct=peak(p[key+'_q']-t['q'],t['q']-t['bg']),
                          x_worst_pct=peak(p[key+'_held']-t['x'],t['x']))
    return assess('freq',rows,err)
def stability():
    root=T/'c_freq'
    assert json.loads((root/'stability/closed.json').read_text())['closed']==192
    samples={'clean':0,'thermal1':4,'thermal2':5,'thermal3':6}
    rows=read('c_freq/results/stability.csv')
    assert len(rows)==len({(r['i'],r['condition'],r['data'],r['prior'],r['budget']) for r in rows})==192
    err=defaultdict(list)
    def peak(a,b):return 100*np.sqrt((np.sum(abs(a)**2,axis=(-2,-1))/np.sum(abs(b)**2,axis=(-2,-1))).max())
    for i in range(6):
        t=raw(root/'vault'/f'{i}.npz')
        for name,j in samples.items():
            with np.load(root/'stability'/f'{i}_{j}.npz') as p:
                for r in (row for row in rows if int(row['i'])==i and row['condition']==name):
                    key='_'.join(r[k] for k in ('data','prior','budget'))
                    check(err,r,q_worst_pct=peak(p[key+'_q']-t['q'],t['q']-t['bg']),
                            x_worst_pct=peak(p[key+'_x']-t['x'],t['x']))
    return assess('stability',rows,err)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    funcs={'A':a,'B':b,'codes':codes,'freq':freq,'stability':stability}
    ap.add_argument('--only',choices=funcs)
    opts=ap.parse_args()
    result={}
    for title,func in funcs.items():
        if opts.only and title!=opts.only:continue
        result[title]=func()
        print(title,result[title])
    if not opts.only:
        (H/'results/crosschecks.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
