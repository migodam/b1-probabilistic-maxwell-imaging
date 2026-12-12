"""Replay stored reciprocal-network endpoints independently. Does not open any vault."""
from pathlib import Path
import json, csv, sys
import numpy as np
from offline import check_seals, save_csv
from forecast import *
from shapes import SHAPES

def recode(s,gamma):
    """Eliminate hidden ports directly, using a separate implementation."""
    h=np.setdiff1d(np.arange(16),ACTIVE)
    aa=s[np.ix_(ACTIVE,ACTIVE)]
    ah=s[np.ix_(ACTIVE,h)]
    hh=s[np.ix_(h,h)]
    currents=np.linalg.solve(np.eye(12)-gamma[:,:,None]*hh,gamma[:,:,None]*ah.T)
    return aa+ah@currents

def revalue(x,S,coded_y,gamma,sigma):
    n=x.shape[0]
    f=np.array([take_upper(recode(s,c)-y) for s,c,y in zip(S,gamma,coded_y)])
    sse=np.sum(abs(f)**2)/sigma**2
    v=x.astype(float)
    reg=.15*np.sum(v**2)+3.*sum(np.sum(np.diff(v,axis=i)**2) for i in range(3))
    return .5*(sse+reg)/1920,np.sqrt(sse/1920)

def audit(batch='formal',single=None):
    folder=SYN/batch
    if single:
        cases=[single]
        methods=METHODS+SHAPES
        contexts=['full','wall60','wall180','first']
    else:
        check_seals(batch)
        seal=json.loads((folder/'sealed.json').read_text())
        cases,methods=seal['cases'],seal['methods']
        contexts=['full']+['first' if z=='first' else 'wall'+z for z in seal['prefixes']]
    table=[]
    for name in cases:
        with np.load(LEGAL/'design.npz') as b: gamma=b['gamma'][:4]
        with np.load(LEGAL/(name+'.npz')) as a:
            coded_y=a['coded_70']
            sigma=float(a['coded_sigma_70'])
        for method in methods:
            base=folder/'runs'/(name+'_'+method)
            m=json.loads(base.with_suffix('.json').read_text())
            hist=m['history']
            with np.load(base.with_suffix('.npz')) as f:
                estimates=f['trajectory']
                networks=f['scat']
                residual=f['residuals']
                assert len(estimates)==len(hist)==len(networks)==len(residual)
                assert np.isfinite(estimates).all() and estimates.min()>=-1e-6 and estimates.max()<=12.00001
                assert np.max(residual)<=1.e-5
                assert np.allclose(np.max(residual,axis=(1,2)),[z['max_residual'] for z in hist],atol=1e-12)
                assert all(h['i']==j for j,h in enumerate(hist))
                assert np.all(np.diff([h['seconds'] for h in hist])>=0)
                if 'network' in m:
                    assert max(r['sigma_max'] for r in m['network'])<1.+1e-9
                    assert max(r['gauge_wave_relative_error'] for r in m['network'])<1.e-10
                for context in contexts:
                    with np.load(folder/'predictions'/context/(base.name+'.npz')) as pred:
                        j=int(pred['selected'])
                        cap=float(pred['wall_limit'])
                        assert int(pred['h1'].size)==768 and pred['h2'].shape==(24,4,4)
                        assert np.isfinite(pred['h1']).all() and np.isfinite(pred['h2']).all()
                        n=m['curr_grid']
                        x=estimates[j].reshape(n,n,n)
                        assert np.array_equal(x,pred['x16' if n==16 else 'x'])
                        h=hist[j]
                        winner=min(r['objective'] for r in hist if r['nf']==4 and (cap<0 or r['seconds']<=cap))
                        assert h['objective']==winner and h['nf']==4 and (cap<0 or h['seconds']<=cap)
                        obj,rms=revalue(x,networks[j],coded_y,gamma,sigma)
                        diff=abs(obj-winner)/winner
                        dr=abs(rms-h['train_sigma'])/h['train_sigma']
                        sym=np.linalg.norm(networks[j]-networks[j].transpose(0,2,1))/np.linalg.norm(networks[j])
                        assert diff<1e-5 and dr<1e-5 and sym<1e-8
                        table.append(dict(target=name,method=method,budget=context,material_grid=n,
                            selected=j,objective_relative=diff,train_rms_relative=dr,network_symmetry=sym,
                            max_linear=float(np.max(residual)),max_held=float(np.max(pred['rcols'])),
                            train_network_replay=float(pred['train_network_replay'])))
    if not single:
        pub=HERE/batch
        pub.mkdir(exist_ok=True)
        save_csv(pub/'audit.csv',table)
    print(batch,len(table),{k:max(r[k] for r in table) for k in
          ('objective_relative','train_rms_relative','network_symmetry','max_linear','max_held','train_network_replay')})

if __name__=='__main__':
    if len(sys.argv)==2:
        audit(single=sys.argv[1])
    else:
        audit()
        audit('cross16')
