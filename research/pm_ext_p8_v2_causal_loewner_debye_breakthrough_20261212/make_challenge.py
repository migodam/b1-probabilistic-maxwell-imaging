"""A offline release generation. This module is never loaded by an estimator."""
import sys, json, csv
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=HERE.parent/'pm_ext_p8_causal_loewner_debye_20261212'
PR=ROOT/'.artifacts'/OLD.name
P4=ROOT/'.artifacts/pm_ext_p4_noise_norm_bae_20261212/c_freq/in'
AUDIT=HERE.parent/'port_maxwell_full_audit_remediation_20261211'
ORIG=ROOT/'.artifacts'/AUDIT.name/'b_regime3/cases'
RUN=ROOT/'.artifacts'/HERE.name/'a'
sys.path.insert(0,str(AUDIT))
import b_regime3_run as net
PARENTS=[l.split('|')[1] for l in (OLD/'A_FREEZE_ZH.md').read_text().splitlines() if l.startswith('|b11_')]
P4N=[k['id']+'__matched_1x' for k in net.DESIGN['new_circuits']]
NEW=json.loads((HERE/'challenge.json').read_text())
NAMES=[f'o{j:02}' for j in range(1,13)]+[e['id'] for e in NEW]
MODES=['clean','jump1','jump2','shift','spike','thermal1','thermal2','thermal3']
assert len(NEW)==10 and len(PARENTS)==12

def truth(name,f):
    if name.startswith('n'):
        design=NEW[int(name[1:])-1]
    else:
        obs=PARENTS[int(name[1:])-1]
        if obs not in P4N:
            return tuple(net.resistor_fixture(f,int(obs[5]),int(obs[10])-1,t) for t in (True,False))
        design=net.DESIGN['new_circuits'][P4N.index(obs)]
    return tuple(net.circuit(design,t,frequency=f) for t in (True,False))

def prepare(i,reps):
    name=NAMES[i]
    q,bg=truth(name,net.F)
    n=q.shape[-1]
    assert all(np.min(np.linalg.eigvalsh(y.real))>0 for y in (q,bg))
    board,feed=net.board(n,online=True),net.feed(net.F,n,2)
    clean=net.receive(board,feed,q)
    x=net.handoff(n,board,feed,q)
    if i<12:
        obs=PARENTS[i]
        with np.load(ORIG/obs/'raw.npz') as z:
            for v,k in [(q,'offline_target_q'),(bg,'offline_background_q'),(x,'offline_x_holdout'),(clean,'offline_clean_wave')]:
                np.testing.assert_allclose(v,z[k],atol=2e-12,rtol=2e-12)
            raw=z['legal_raw_wave']
        sources=[obs]+[reps[obs,j] for j in (1,2,3)]
        repeats=[np.load(PR/'repeat/legal'/(k+'.npz'))['legal_raw_wave'] for k in sources[1:]]
    else:
        obs=name
        seed=NEW[i-12]['seed']
        sources=['P8v2_noise_'+str(seed+j) for j in range(4)]
        raw,*repeats=[clean+net.SIGMA*net.fresh_noise(clean,seed+j) for j in range(4)]
    idx=np.random.default_rng(2026121280+i).choice(np.arange(1,140),3,replace=False)
    src_i=None
    if obs in P4N:
        src_i=P4N.index(obs)
        idx[:2]=np.random.default_rng(2026121204+src_i).choice(np.arange(1,140),2,replace=False)
    y1=raw.copy()
    y1[-1,idx[0]]+=clean[-1,idx[0]]*np.expm1(1j*np.deg2rad(15))
    y2=y1.copy()
    y2[-1,idx[1]]+=clean[-1,idx[1]]*np.expm1(-1j*np.deg2rad(15))
    ys=raw.copy()
    ys[-1,:-1]+=np.diff(clean[-1],axis=0)
    ya=raw.copy()
    ya[-1,idx[2]]+=clean[-1,idx[2]]*(.7*np.exp(1j*np.deg2rad(27))-1)
    sweeps=[raw,y1,y2,ys,ya,*repeats]
    versions=[sources[0],*(f'{sources[0]} + {m}' for m in MODES[1:5]),*sources[1:]]
    if src_i is not None:
        with np.load(P4/f'{src_i}.npz') as z:
            for j,k in enumerate((0,1,2,3,5,6,7)):
                np.testing.assert_allclose(z['waves'][j],sweeps[k],rtol=0,atol=1e-13)
                sweeps[k]=z['waves'][j]
                versions[k]=obs+'__p4cf_'+MODES[k]
    for y in sweeps:
        assert y.shape==(8,141,n,n) and np.isfinite(y).all()
    for y in sweeps[1:5]:assert np.array_equal(y[:-1],raw[:-1])
    np.savez_compressed(RUN/'vault'/f'{name}.npz',q=q,bg=bg,x=x,clean=clean,idx=idx)
    return obs,n,sweeps,versions,idx

def main():
    if (RUN/'acquired.json').exists():raise RuntimeError('Keep original inputs. Choose a clean replay root.')
    for d in ['legal','vault']:(RUN/d).mkdir(exist_ok=True,parents=True)
    (HERE/'evidence').mkdir(exist_ok=True)
    with (OLD/'evidence/repeat_sources.csv').open() as f:
        reps={(r['parent'],int(r['repeat'])):r['id'] for r in csv.DictReader(f)}
    rng=np.random.default_rng(872161)
    seq=iter(rng.permutation(np.arange(1,177)))
    rows=[]
    t,c=perf_counter(),process_time()
    for i,name in enumerate(NAMES):
        obs,n,sweeps,versions,idx=prepare(i,reps)
        for m,y,source in zip(MODES,sweeps,versions,strict=True):
            rid=f'r{next(seq):04}'
            np.savez_compressed(RUN/'legal'/f'{rid}.npz',legal_raw_wave=y)
            loc={'jump1':idx[:1],'jump2':idx[:2],'spike':idx[2:]}.get(m,())
            rows.append(dict(id='p8v2_a_'+name+'_'+m,token=rid,object=name,panel='old' if i<12 else 'blind',
                              network=obs,ports=n,mode=m,source=source,bins=','.join(map(str,loc)),acquisition_s=.008*(5+141*n)))
    assert len(rows)==176
    net.write_csv(HERE/'evidence/a_observations.csv',rows)
    cost=dict(n=176,networks=22,wall=perf_counter()-t,cpu_s=process_time()-c)
    (RUN/'acquired.json').write_text(json.dumps(cost,indent=2)+'\n')
    print(cost)
if __name__=='__main__':main()
