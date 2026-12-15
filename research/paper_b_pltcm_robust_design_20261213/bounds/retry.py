"""Secondary feasibility recovery. Preserve the initial attempts and every target.
No material labels, held-out waves, final objective values or other changes.
"""
import shutil
from match import *
from scipy.optimize import linprog
def recover(target,p,ext):
    y=p/target-1.
    a=np.vstack([np.ones(len(p)),y.T])
    cost=np.linalg.norm(y,axis=1)
    ext=list(dict.fromkeys(ext.tolist()))
    for n in range(min(17,len(ext)),-1,-1):
        start=ext[:n]
        floor=np.zeros(len(p));floor[start]=.035
        res=linprog(cost,A_eq=a,b_eq=[20,0,0],bounds=np.stack([floor,np.full(len(p),10.)],1),method='highs')
        if not res.success:continue
        ids=list(dict.fromkeys(start+np.flatnonzero(res.x>1.e-8).tolist()))
        if len(ids)>20:continue
        for j in np.argsort(cost):
            if len(ids)==20:break
            if j not in ids:ids.append(int(j))
            if len(ids)==20:break
        if len(ids)!=20:continue
        w=dwell(p[ids],target,floor=.035)
        if w is not None:return np.array(ids),w,n
    raise ValueError('No feasible 20-state support')
def run():
    st=d.clock()
    orig=OUT/'initial';orig.mkdir(exist_ok=True)
    for name in ['echo.csv','matched.csv','schedules.json']:
        if not (orig/name).exists():shutil.copyfile(OUT/name,orig/name)
    schedules=json.loads((orig/'schedules.json').read_text())
    detail=list(csv.DictReader((orig/'echo.csv').open()))
    summ=list(csv.DictReader((orig/'matched.csv').open()))
    for rec in summ:
        name=rec['label'];k=rec['arm']
        tag=name+'_'+k; el=schedules[tag]
        if len(el)==4:continue
        shape,arm=k.split('_')
        t=next(t for t in TRIALS if t.name==shape)
        for j,f in enumerate(F):
            if any(x['f']==f for x in el):continue
            # Use the same target from the already balanced reference arm.
            target=np.asarray(next(x['target'] for x in schedules[name+'_'+shape+'_S'] if x['f']==f))
            ext=np.load(OUT/('proof_'+k+'.npz'))['extremes'][j]
            p=positions(f,k)
            ids,w,n=recover(target,p,ext)
            value=w@p[ids]/20
            err=max(abs(10*np.log10(value/target)))
            assert len(set(ids))==20 and min(w)>=.035-1.e-8 and err<1.e-7
            detail.append(dict(group=name,arm=k,f=f,err_dB=err,bounce_dB=10*np.log10(value[0]),
                           ball_dB=10*np.log10(value[1]),small=w.min(),large=w.max(),prefix=n))
            el.append(dict(f=f,ids=ids,w=w,target=target))
        el.sort(key=lambda x:x['f'])
        assert [a['f'] for a in el]==list(F)
        ops=[State(t,arm,f) for f in F]
        A=stack(ops,np.stack([a['ids'] for a in el]),np.stack([a['w'] for a in el]))
        r,ro,opmax,s,o=inspect(A)
        np.savez_compressed(OUT/(tag+'.npz'),s=s,o=o)
        rec.update(tones=4,rank=r,odd=ro,odd_max=opmax)
        print(rec)
    d.table(OUT/'echo.csv',detail);d.table(OUT/'matched.csv',summ);d.dump(OUT/'schedules.json',schedules)
    d.dump(OUT/'retry_cost.json',d.runtime(st))
if __name__=='__main__':run()
