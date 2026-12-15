"""Re-evaluate endpoints using frozen material and predicted complex waves."""
from scope import *
import csv
def verify():
    rows=list(csv.DictReader((DATA/'samples.csv').open()))
    summary=list(csv.DictReader((DATA/'summary.csv').open()))
    assert len(rows)==128 and len(summary)==16
    seen=set(); worst=0.
    ref=np.load(d.DATA/'offline/hold_S1_main_new.npz')
    labels=np.load(d.DATA/'offline/blind.npz')
    raw=np.load(DATA/'audit.npz')
    powers=raw['powers']
    coords=raw['coords']
    for i,row in enumerate(rows):
        a,e,m=[row[k] for k in ('arm','env','method')]
        j=int(row['id'].split('_')[-1])-1
        assert labels['ids'][j]==row['id']
        key=(a,e,m,j)
        assert key not in seen
        seen.add(key)
        obj=np.load(fitpath(a,e,m,j))
        x=obj['x']
        got=d.geometry(x.reshape(8,8,8),labels['x'][j])
        for k in ('H','O'):
            got[k]=d.rel(raw[k][i],ref[k][j])
            got[k+'_obs']=d.rel(raw[k][i],ref[k+'_obs'][j])
        sv=obj['s']
        atten={'E':np.zeros_like(sv),'H':(sv>1e-6*sv[0]).astype(float),
               'S':sv**2/(3+sv**2),'A':sv**2/(3+sv**2)}[m]
        res=powers[i]-coords[i]**2@atten
        for k,r in zip(('signal_power','shift_power','noise_power'),res/powers[i]):
            got[k]=r
        got['adjusted']=np.sqrt(res[-1]/(1600-atten.sum()))
        got['cost']=inv.penalty(x,'primary')[0]+res[-1]/2
        got['training']=np.linalg.norm(obj['raw'])/40
        delta=max(abs(float(row[k])-v)/max(1,abs(v)) for k,v in got.items())
        worst=max(worst,float(delta))
        assert delta<1.e-8,(key,delta)
        assert row['stop']==str(obj['stop'])
        assert int(row['nfev'])==len(obj['hist'])
        if m=='E':
            base=np.load(inv.fitpath(a,e,'new','primary','empty',j))
            np.testing.assert_allclose(x,base['x'],rtol=1.e-5,atol=1.e-6)
    for r in summary:
        sel=[q for q in rows if all(q[k]==r[k] for k in ('arm','env','method'))]
        assert len(sel)==8
        for k in ['rel','IoU','H','O','inside','bg_rms','volume','signal_power','shift_power']:
            assert abs(np.median([float(q[k]) for q in sel])-float(r[k]))<1.e-10
        for k in ['all','dual','image','all_obs','dual_obs']:
            assert int(r[k])==sum(int(q[k]) for q in sel)
    for a in ARMS:
        sv=np.load(DATA/f'sphere_{a}.npz')
        for m in ('H','S'):
            assert np.all(sv[m]<=sv['E']+1.e-8)
    print('paired endpoints',len(seen),'summary rows',len(summary),'worst scaled discrepancy',worst)
if __name__=='__main__':verify()
