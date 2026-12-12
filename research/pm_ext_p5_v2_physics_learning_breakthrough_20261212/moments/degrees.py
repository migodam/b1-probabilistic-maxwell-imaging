"""Offline physical and statistical checks after all open-wave forecasts are sealed."""
from evaluate import *
from gallery import GROUPS
import itertools
# Independent construction via tensor products. Columns ordered by subset size.
axis=np.array([[1.,-1.],[1.,1.]])/np.sqrt(2.)
W=np.kron(np.kron(axis,axis),axis)[:,[0,1,2,4,3,5,6,7]]
spans=[slice(0,1),slice(1,4),slice(4,7),slice(7,8)]
def split(x):
    u=x.reshape(12,2,12,2,12,2).transpose(0,2,4,1,3,5).reshape(-1,8)
    return u@W
def corr(x,y):
    a,b=x-x.mean(),y-y.mean()
    d=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/d) if d>1e-29 else None
def modes():
    verify()
    assert np.max(abs(W.T@W-np.eye(8)))<1.e-13
    pace=timer()
    comp=records('components')
    errs=[];ats=[];prior=[];effects=[];cellrows=[]
    for group,items in GROUPS.items():
        for idx,(name,title) in enumerate(items):
            with np.load(truthfile(group,name)) as z:truth=z['x_fine']
            norm=float(np.sum(truth**2));coef=split(truth)
            for db in (70,80):
                case=dict(group=group,target=name,snr=db)
                ee={}
                for arm in ('A','X','V','C'):
                    f=Y/f'results/{group}/{group}{idx:02}_{db}_{arm}.npz'
                    with np.load(f) as p:
                        if arm=='A':
                            lev=p['lev'].reshape(8,-1).T
                            vals=dict(**case,rank=float(lev.sum()))
                            for j,q in enumerate(spans):vals['ell'+str(j)]=float(lev[:,q].mean())
                            ats.append(vals)
                        if arm=='V' and group=='old':
                            with np.load(J/f'trajectory/results/old/old{idx:02}_{db}_A.npz') as prior_a:
                                rec=dict(**case)
                                for key in ['input','coarse_history','block_history','last_history','learned','end_fit','end_material','end_h1','end_h2']:
                                    rec[key+'_bits']=int(prior_a[key].tobytes()==p[key].tobytes())
                                    rec[key+'_diff']=rel(p[key],prior_a[key])
                                rec['identical']=int(all(rec[k] for k in rec if k.endswith('_bits')))
                                prior.append(rec)
                        for row in select(comp,**case,arm=arm):
                            stage=row['stage']
                            a=p[stage].reshape(truth.shape)
                            e=(split(a)-coef)**2/norm
                            levels=np.array([e[:,q].sum(1) for q in spans])
                            assert abs(levels.sum()-float(row['energy']))<1e-11
                            assert abs(levels[0].sum()-float(row['mean_error']))<1e-11
                            ee[arm,stage]=levels
                            errs.append(dict(**case,arm=arm,stage=stage,**{'E'+str(j):float(z.sum()) for j,z in enumerate(levels)}))
                for stage in ('learned','end_material'):
                    for degree,q in enumerate(spans):
                        l=lev[:,q].mean(1)
                        for ref,st in [('X',stage),('A','frozen')]:
                            gain=ee[ref,st][degree]-ee['A',stage][degree]
                            # Equal number of coarse blocks in each quarter. Split without labels.
                            bins=np.argsort(l,kind='stable').reshape(4,-1)
                            cellrows.append(dict(**case,stage=stage,ref='h' if ref=='A' else ref,degree=degree,
                                corr=corr(l,gain),gain=float(gain.sum()),
                                **{'q'+str(j+1):float(gain[ii].sum()) for j,ii in enumerate(bins)}))
                pace()
    write_csv(E7/'degrees.csv',errs);write_csv(E7/'leverages.csv',ats)
    write_csv(E7/'degree_cells.csv',cellrows);write_csv(E7/'replay_v.csv',prior)
    for g in GROUPS:
        for stage in ('learned','end_material'):
            for ref in (['h','X','V']+(['C'] if stage=='end_material' else [])):
                for j in range(4):
                    d=[];a=[];x=[]
                    for name,_ in GROUPS[g]:
                        rows=select(errs,group=g,target=name)
                        z=select(rows,arm='A',stage=stage)
                        b=select(rows,arm='A' if ref=='h' else ref,stage='frozen' if ref=='h' else stage)
                        assert len(z)==len(b)==2
                        k='E'+str(j)
                        a.append(mean(z,k));x.append(mean(b,k))
                        d.append(a[-1]-x[-1])
                    effects.append(dict(group=g,stage=stage,degree=j,ref=ref,n=len(d),A=float(np.mean(a)),peer=float(np.mean(x)),
                        delta=float(np.mean(d)),lower=int(np.count_nonzero(np.array(d)<0))))
    write_csv(E7/'degree_gain.csv',effects)
    print('Per-degree Parseval check',len(errs),'conditions | prior replay',sum(q['identical'] for q in prior),'of',len(prior))
def alarms():
    _,batch=verify()
    outcomes=records('scores')
    pressure=records('pressure');jobs=records('jobs')
    rows=[];summary=[];pace=timer()
    for ids,p in batch:
        if ids['arm']!='A':continue
        n,g,db=ids['target'],ids['group'],ids['snr']
        r=unique(jobs,task=ids['task'])
        if g=='stress':
            q=unique(pressure,task=ids['task'])
            h1,h2=float(q['h1']),float(q['h2'])
            with np.load(J/f"data/ood/{ids['idx']:04}.npz") as z:y=z['h2'];sig=float(z['sigma'])
        else:
            q=unique(outcomes,arm='A',target=n,snr=db)
            h1,h2=float(q['h1_sigma']),float(q['h2_sigma'])
            with np.load(truthfile(g,n)) as z:y=z['h2_'+str(db)];sig=float(z['h2_sigma_'+str(db)])
        v=dict(**ids,h1=h1,h2=h2,fail_h2=int(h2>12),fail_any=int(h2>12 or h1>9),original=int(q['alert']),
               fit=float(r['fit_sigma']),rho=float(r['risk']),rho_raw=float(r['risk_raw']),
               shrink=float(r['filtered'])/max(float(r['source']),1.e-25))
        v.update(weak=int(v['rho']>12.),plain=int(v['rho_raw']>12.),either=int(v['rho']>12 or v['original']))
        assert v['fail_any']==1-int(q['waves'])
        with np.load(p) as z:
            err=take_upper(y-z['end_h2'])
            assert abs(np.linalg.norm(err)/sig/math.sqrt(480)-h2)<1.e-8
            for key,a in [('weak','rho'),('plain','rho_raw')]:
                vec=z['end_'+key]
                assert abs(np.linalg.norm(vec)/sig/math.sqrt(480)-v[a])<1.e-8
                v[key+'_cos']=float(np.vdot(vec,err).real/max(1.e-25,np.linalg.norm(vec)*np.linalg.norm(err)))
        rows.append(v)
        pace()
    assert len(rows)==29
    for g,db in sorted({(r['group'],r['snr']) for r in rows}):
        a=select(rows,group=g,snr=db)
        for truth,rule in itertools.product(['fail_h2','fail_any'],['original','weak','plain','either']):
            vals=np.zeros((2,2),int)
            for w in a:vals[w[truth],w[rule]]+=1
            summary.append(dict(group=g,snr=db,n=len(a),truth=truth,rule=rule,
                   tp=vals[1,1],fn=vals[1,0],fp=vals[0,1],tn=vals[0,0]))
    write_csv(E7/'alert_cases.csv',rows);write_csv(E7/'alert_counts.csv',summary)
    print('Risk audits',len(rows),'cases',len(summary),'tables')
if __name__=='__main__':modes();alarms()
