"""Secondary equal-power comparisons. Known standards only."""
import csv
from certify import *
import fine
from screen import hull
from scipy.spatial import ConvexHull
from codesign import dwell
TRIALS=grid()[:3]
names=[t.name+'_'+a for t in TRIALS for a in 'ST']
def calibrate():
    rows=[]
    for t,arm in product(TRIALS,'ST'):
        k=t.name+'_'+arm
        for f in F:
            key=f'ball_{k}_{round(1000*f)}'
            file=OUT/(key+'.npz')
            if '--resume' in sys.argv and file.exists():
                rows.append(json.loads(str(np.load(file)['row'])))
                continue
            st=d.clock();op=State(t,arm,f)
            legacy={'flat_S':'S1','roof_T':'B010'}.get(k,None)
            if legacy:
                src=P/'data/calibration'/f'{legacy}_main_{round(1000*f)}.npz'
                with np.load(src) as o:z=o['z'];zb=o['zb'];r=float(o['err'])
            else:
                box=Box(t.shape,arm,12,f)
                z=box.zp;zb,r=fine.one(box,d.ball(16).reshape([16]*3))
                del box
            gap=d.rel(op.z,z)
            assert gap<1.e-10 and r<1.e-9
            row=dict(key=key,from_parent=legacy or '',relative=gap,residual=r,**d.runtime(st))
            rows.append(row)
            np.savez_compressed(file,zb=zb,z=z,row=json.dumps(row))
            print(row,flush=True)
            d.table(OUT/'standard.csv',rows)
    d.table(OUT/'standard.csv',rows)
def positions(f,k):
    with np.load(OUT/f'ball_{k}_{round(1000*f)}.npz') as o:
        return h.powers(o['z'],o['zb'],f,h.CODES)
def coverage(p,target):
    eq=ConvexHull(p/target).equations
    return min(-(eq[:,:2].sum(1)+eq[:,2]))
def plan_codes(target,p,ext,rng):
    y=p/target-1
    # Try the longest prefix with the hull controls. All 20 codes are distinct.
    ext=list(dict.fromkeys(ext.tolist()))
    for n in range(min(20,len(ext)),-1,-1):
        ang=2*np.pi*np.arange(20-n)/max(20-n,1)
        chosen=ext[:n]
        for k in (y@np.stack([np.cos(ang),np.sin(ang)])).argmax(0):
            if k not in chosen:chosen.append(k)
        while len(chosen)<20:
            k=rng.integers(len(p))
            if k not in chosen:chosen.append(k)
        ids=np.array(chosen)
        w=dwell(p[ids],target,floor=.035)
        if w is not None:return ids,w,n
    return None,None,None
def run():
    calibrate();rng=np.random.default_rng(2773299)
    schedules={};margins=[];detail=[];summ=[]
    st=d.clock()
    targets=json.loads((d.DATA/'frozen_layout.json').read_text())['targets']
    for j,f in enumerate(F):
        p={k:positions(f,k) for k in names}
        original=np.array(targets[str(f)]['point'])
        common,margin=hull(list(p.values()))
        coord={t.name:hull([p[t.name+'_'+a] for a in 'ST']) for t in TRIALS}
        for k in names:
            prefix=k.split('_')[0]
            own,m=coord[prefix]
            margins.append(dict(arm=k,f=f,parent_margin=coverage(p[k],original),
                                joint_margin=margin,pair_margin=m))
            for label,(target,r) in [('pair',(own,m)),('joint',(common,margin))]:
                item=schedules.setdefault(label+'_'+k,[])
                if r<=0:continue
                ext=np.load(OUT/('proof_'+k+'.npz'))['extremes'][j]
                ids,w,n=plan_codes(target,p[k],ext,rng)
                if ids is None:continue
                value=w@p[k][ids]/20.
                err=max(abs(10*np.log10(value/target)))
                assert err<1.e-7 and len(set(ids))==20 and w.min()>.035-1.e-8
                item.append(dict(f=f,ids=ids,w=w,target=target))
                detail.append(dict(group=label,arm=k,f=f,err_dB=err,bounce_dB=10*np.log10(value[0]),
                          ball_dB=10*np.log10(value[1]),small=w.min(),large=w.max(),prefix=n))
    d.table(OUT/'margins.csv',margins)
    d.table(OUT/'echo.csv',detail)
    d.dump(OUT/'schedules.json',schedules)
    for t,arm in product(TRIALS,'ST'):
        k=t.name+'_'+arm
        ops=[State(t,arm,f) for f in F]
        for label in ('pair','joint'):
            item=schedules[label+'_'+k]
            n=len(item);r=ro=opmax=''
            if n==4:
                assert [a['f'] for a in item]==list(F)
                A=stack(ops,np.stack([a['ids'] for a in item]),np.stack([a['w'] for a in item]))
                r,ro,opmax,s,o=inspect(A)
                np.savez_compressed(OUT/(label+'_'+k+'.npz'),s=s,o=o)
            summ.append(dict(label=label,arm=k,tones=n,rank=r,odd=ro,odd_max=opmax))
            print(summ[-1],flush=True)
    d.table(OUT/'matched.csv',summ);d.dump(OUT/'matching_cost.json',d.runtime(st))
def anchors():
    rows=[];st=d.clock()
    for bg in ['air','uniform','offset']:
        for label,shape,arm in [('S1','box','S'),('S2','roof','T')]:
            t=Trial('custom',shape=shape,bg=bg)
            ops=[]
            for f in F:
                path=OUT/(cname(shape,arm,12,f,bg)+'.npz')
                if not path.exists():
                    assert label=='S2'
                    b=Box(shape,arm,12,f)
                    a=(*b.fields(8,True),b.q)
                    for kind in ['uniform','offset']:
                        name=OUT/(cname(shape,arm,12,f,kind)+'.npz')
                        x=calibration(kind);z,e=d.material(a,x)
                        err=la.norm(e-a[1]-a[2]@(np.repeat(x,3)[:,None]*e))/la.norm(a[1])
                        assert err<1.e-10
                        np.savez_compressed(name,z=z,e=e,q=b.q,x=x,residual=err)
                    del b,a
                ops.append(State(t,arm,f))
            r,ro,omax,s,_=inspect(shot(ops))
            rows.append(dict(background=bg,arm=label,rank=r,odd=ro,odd_max=omax,weak=s[r-1],next=s[r]))
            print(rows[-1],flush=True)
    d.table(OUT/'parent_plan.csv',rows)
    d.dump(OUT/'anchors_cost.json',d.runtime(st))
if __name__=='__main__':run();anchors()
