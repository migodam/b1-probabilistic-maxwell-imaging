"""Secondary feasibility check only. Do not move a new entrant into the frozen leaderboard."""
from common_b import *
import codesign
from scipy.optimize import linprog
def check(name):
    st=d.clock();out=OUT/'rescue';out.mkdir(exist_ok=True)
    plan={};zz=[];jj=[];hh=[];rows=[]
    for f in h.FS:
        r=np.load(OUT/'high'/name/f'{f}.npz')
        p=h.powers(r['z'],r['zb'],f,h.CODES)
        y=p/target[f]-1
        lp=linprog(np.sum(y*y,axis=1),A_eq=np.vstack((np.ones(len(y)),y.T)),b_eq=[20,0,0],bounds=(0,9.),method='highs')
        assert lp.success
        ids=np.flatnonzero(lp.x>1e-8).tolist()
        rng=np.random.default_rng(45912)
        pad=np.argsort(la.norm(y,axis=1))
        for j in range(65):
            sel=list(ids)
            for idx in np.argsort(-(y@np.array([np.cos(j),np.sin(j)])))[:2]:
                if idx not in sel:sel.append(int(idx))
            for ix in (pad if not j else rng.permutation(pad[:500])):
                if len(sel)==20:break
                if ix not in sel:sel.append(int(ix))
            w=codesign.dwell(p[sel],target[f],.035)
            if w is not None:break
        if w is None:
            # Largest support of an interior 20-atom hull
            for k in range(256):
                sel=rng.choice(len(y),20,replace=False)
                w=codesign.dwell(p[sel],target[f],.035)
                if w is not None:break
        assert w is not None
        plan[str(f)]=dict(codes=h.CODES[sel],weights=w,route=[0]*20)
        a=assembled(name,f)
        cfg=config(plan,f)
        zz.append(block(a,f,cfg,np.zeros(512))[0]);x,T,_,_=block(a,f,cfg,d.ball(8))
        jj.append(x);hh.append(T)
        rows.append(dict(id=name,f=f,err_db=max(abs(10*np.log10((w@p[sel]/20)/target[f]))),minw=w.min(),maxw=w.max()))
    z=metric(np.vstack(zz),hh,8)
    d.table(out/'echo.csv',rows)
    d.dump(out/'plan.json',plan)
    d.dump(out/'result.json',dict(id=name,empty=z['rank'],empty_odd=z['odd'],**metric(np.vstack(jj),hh,8),**d.runtime(st)))
if __name__=='__main__':check('L020')
