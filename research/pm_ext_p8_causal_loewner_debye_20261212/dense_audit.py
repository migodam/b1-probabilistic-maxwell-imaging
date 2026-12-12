"""Offline independent partial fractions and off-grid audit against the 12 netlists."""
from pathlib import Path
import csv,json
import numpy as np
from a_run import WORK,IDS,CASES,parent,EVIDENCE

def direct(z,f):
    n,k=int(z['n']),int(z['selected'])
    a=z[f'coeff_{k}']
    s=1j*np.asarray(f)[:,None]
    val=a[0]+s*a[1]+a[2]/s
    idx=3
    for p in z[f'poles_{k}']:
        assert p.real<0
        if p.imag:
            r=a[idx]+1j*a[idx+1]
            val+=r/(s-p)+r.conj()/(s-p.conjugate())
            idx+=2
        else:
            val+=a[idx]/(s-p)
            idx+=1
    assert idx==len(a)
    out=np.empty((len(s),n,n),complex)
    i,j=np.triu_indices(n)
    out[:,i,j]=out[:,j,i]=val
    return out

def truth(obs,freq):
    for d in parent.DESIGN['new_circuits']:
        if obs==d['id']+'__matched_1x':
            return [parent.circuit(d,t,frequency=freq) for t in (True,False)]
    n=int(obs[5]); seed=int(obs[10])-1
    return [parent.resistor_fixture(freq,n,seed,t) for t in (True,False)]

def choose(o,folder):
    meta=json.loads((WORK/folder/(o+'.json')).read_text())
    rows=meta['rows']
    valid=[r for r in rows if not r['failure']]
    opt=min(valid,key=lambda r:r['sse']+2*r['k']*r['N']/(r['N']-r['k']-1))
    assert opt['selected'] and opt['certified'] and opt['crossings']==0 and min(opt[k] for k in ('e_floor','d_floor','k_floor'))>=0
    return opt

def main():
    assert all((WORK/phase/(o+'.npz')).is_file() for phase in ('seal','extended') for o in IDS)
    f=np.linspace(.5,4.,14001)
    rows=[]
    for obs in IDS:
        y,yb=truth(obs,1e9*f)
        with np.load(CASES/obs/'raw.npz') as raw:
            for a,b in ((y,'offline_target_q'),(yb,'offline_background_q')):
                np.testing.assert_allclose(a[::100],raw[b],rtol=1e-11,atol=1e-12)
        orig=choose(obs,'seal')
        for phase in ('seal','extended'):
            opt=choose(obs,phase)
            trigger=orig['sse']>2*orig['N']
            if phase=='extended' and not trigger: assert orig['order']==opt['order']
            with np.load(WORK/phase/(obs+'.npz')) as z:
                assert opt['order']==int(z['selected'])
                pred=direct(z,f)
                np.testing.assert_allclose(pred[::100],z['third_arm_vf_pr'],atol=1e-9,rtol=1e-10)
                err=100*np.linalg.norm(pred-y,axis=(1,2))/np.linalg.norm(y-yb,axis=(1,2))
                grid=np.arange(len(f))%100==0
                row=dict(observation=obs,phase=phase,order=opt['order'],trigger=trigger,
                         sampled_pct=err[grid].max(),dense_pct=err.max(),offgrid_pct=err[~grid].max(),
                         worst_GHz=f[err.argmax()],conductance_min=np.linalg.eigvalsh(pred.real).min(),
                         d_floor=opt['d_floor'],e_floor=opt['e_floor'],k_floor=opt['k_floor'],
                         ham_gap=opt['ham_gap'],white_sse=opt['sse'],n_real=opt['N'])
                assert row['conductance_min']>0
                rows.append(row)
                print(phase,obs,opt['order'],'grid/dense',round(row['sampled_pct'],5),round(row['dense_pct'],5))
    with (EVIDENCE/'dense_q.csv').open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=rows[0],lineterminator='\n')
        w.writeheader(); w.writerows(rows)
if __name__=='__main__': main()
