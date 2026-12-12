"""Offline physical and statistical checks after all open-wave forecasts are sealed."""
from evaluate import *
import itertools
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
if __name__=='__main__':alarms()
