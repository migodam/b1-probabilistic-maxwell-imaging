"""Exact nonlinear wave decomposition and crossed readouts of *archived* P6 images."""
from core import *


def identity(pred,anchor,truth,empty):
    a=anchor-truth
    b=pred-anchor
    s=rms(truth-empty)
    err=rms(pred-truth)
    u,v=rms(a),rms(b)
    cross=2*np.vdot(a,b).real/len(a)
    residual=abs(err**2-u**2-v**2-cross)/(u**2+v**2)
    assert residual<5e-13
    return dict(signal=s,grid=u,estimation=v,total=err,cross=cross,
                cosine=cross/(2*u*v),cancelled=-cross/(u*u+v*v),
                grid_rel=u/s,estimate_rel=v/s,relative=err/s,
                grid_snr=u/CSIG,estimate_snr=v/CSIG,total_snr=err/CSIG,
                norm_residual=residual)


def readout(geometry,circuit,n):
    m=fixture(geometry,n)
    if circuit=='cal':
        p=D['cal']['active']
        m[0][p,p]+=1j*CAL['d_active']
    return m


def analyze():
    start=now()
    t=parents()
    parent={k:oldset(k) for k in NAMES}
    rows=[];cross=[];archive={};largest=[]
    for name in NAMES:
        legal,data,fit,n8=parent[name]
        d=D[name]
        m=fixture(name)
        signals=[(data['target'],n8['target'],legal['blank']),(data['held'],n8['held'],data['held_empty'])]
        for i,obj in enumerate(CASES):
            ref5=evaluate(m,d,project(t['fine'][i]))
            pred5=evaluate(m,d,fit['x'][i])
            for j,col in enumerate(['pred','held']):
                largest.append(np.max(abs(pred5[j]-fit[col][i])))
                np.testing.assert_allclose(pred5[j],fit[col][i],atol=1e-11,rtol=1e-10)
                obs='A' if j==0 else 'H'
                for ix,n in enumerate([6,8]):
                    y=signals[j][ix][i]
                    zero=signals[j][-1]
                    stats=identity(fit[col][i],ref5[j],y,zero)
                    item=f'{name}_{i+1:02}_n{n}_{obs}'
                    archive[item]=np.stack([y-zero,ref5[j]-y,fit[col][i]-ref5[j],fit[col][i]-y])
                    rows.append(dict(arm=name,object=obj,vol=n,readout=obs,key=item,**stats))
    for geom,protocol in product(NAMES[:2],NAMES):
        d=D[protocol]
        m5=readout(geom,protocol,5)
        m6=readout(geom,protocol,6)
        _,h0=blank(m5,d)
        for j,obj in enumerate(CASES):
            _,h6=evaluate(m6,d,t['truth'][j])
            _,h5=evaluate(m5,d,project(t['fine'][j]))
            for name in NAMES:
                x=parent[name][2]['x'][j]
                _,h=evaluate(m5,d,x)
                metrics=identity(h,h5,h6,h0)
                if geom==physical(protocol):
                    np.testing.assert_allclose(h6,parent[protocol][1]['held'][j],atol=2e-11,rtol=1e-9)
                if geom==physical(name) and protocol==name:
                    np.testing.assert_allclose(h,parent[name][2]['held'][j],atol=2e-11,rtol=1e-9)
                key=f'{name}_{geom}_{protocol}_{j+1:02}'
                archive[key]=np.stack([h6-h0,h5-h6,h-h5,h-h6])
                cross.append(dict(geometry=geom,protocol=protocol,estimate=name,object=obj,key=key,
                                  original_fixture=int(geom==physical(protocol)),**metrics))
    tab('vector_split.csv',rows)
    keys=('signal','grid','estimation','total','cross','cosine','cancelled','grid_rel','estimate_rel','relative',
          'grid_snr','estimate_snr','total_snr')
    sm=summary(rows,['arm','vol','readout'],keys)
    tab('vector_medians.csv',sm)
    tab('crossed.csv',cross)
    tab('crossed_medians.csv',summary(cross,['geometry','protocol','estimate'],keys))
    np.savez_compressed(OUT/'components.npz',**archive)
    ratios=[]
    for n in [6,8]:
        for name in NAMES[1:]:
            arm=lambda key:[r for r in rows if r['arm']==key and r['vol']==n and r['readout']=='H']
            for c,v in zip(arm('closed'),arm(name)):
                assert c['object']==v['object']
                u,den,ratio=v['total']/c['total'],c['signal']/v['signal'],v['relative']/c['relative']
                assert abs(u*den/ratio-1)<1e-12
                ratios.append(dict(arm=name,vol=n,object=c['object'],abs_factor=u,inverse_signal=den,total_factor=ratio))
    tab('paired_ratio.csv',ratios)
    for r in sm:
        if r['vol']==6 and r['readout']=='H': print(r)
    receipt('split',start,max_replay_abs=max(largest),energy_identity_max=max(r['norm_residual'] for r in rows+cross))

if __name__=='__main__':analyze()
