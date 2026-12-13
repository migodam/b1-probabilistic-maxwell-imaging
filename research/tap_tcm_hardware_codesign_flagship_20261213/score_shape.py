"""Run only on completed material and shape batches. No modification of any fit."""
import score as sc
from score import d,h,v,ins,acquire,model,np
import sys
def assess(key,check=False):
    base=d.ROOT/'shape/data'
    for arm in sc.ARMS[:3]:
        for j in range(1,9):assert (base/f'{arm}_{key}/{j:02d}.npz').exists()
    X,ids=acquire.truth(key)
    totals=[]
    for arm in sc.ARMS[:3]:
        st=d.clock()
        load=[dict(np.load(base/f'{arm}_{key}/{k+1:02d}.npz')) for k in range(8)]
        xs=np.array([a['x'] for a in load])
        rows=[]
        for a,x,ref,i in zip(load,xs,X,ids):
            m=d.geometry(a['x16'],ref)
            idx=int(a['winner'])
            assert np.array_equal(a['all_x'][idx].reshape(x.shape),x)
            rows.append(dict(arm=arm,cohort=key,id=i,winner=str(a['kinds'][idx]),**sc.extent(x,ref),render_rel=m['rel'],render_IoU=m['IoU']))
        m=ins.metal(arm);P={}
        for f,k in [(3.,'H'),(h.TEST,'O')]:
            rng=np.random.default_rng(13122027+round(f*1000)+dict(new=381,confirm=976)[key])
            for nom,suffix in [('S1',''),(m,'_own')]:
                y=sc.truth_wave(nom,'main',key,f)
                if not suffix:eps=h.SIG*(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))
                a=model.model(nom,f,8)
                p=np.array([sc.read(v.wave(a,x.ravel())[0],f)-sc.read(a[0],f) for x in xs]);del a
                P[k+suffix]=p
                for row,yy,pred,e in zip(rows,y,p,eps):
                    row.update(sc.waveerr(pred,yy,e,k+suffix))
        for row in rows:
            row['dual']=int(max(row['H'],row['O'])<=.1);row['dual_own']=int(max(row['H_own'],row['O_own'])<=.1)
            row['image']=int(row['rel']<=.45 and row['IoU']>=.65)
            row['all']=row['image']*row['dual'];row['all_own']=row['image']*row['dual_own']
        pth=base/f'{arm}_{key}/reads.npz'
        if check:
            for k,p in P.items():np.testing.assert_allclose(np.load(pth)[k],p,atol=1e-10,rtol=1e-7)
        else:np.savez_compressed(pth,**P,**d.runtime(st))
        print(arm,key,np.round([np.median([r[k] for r in rows]) for k in ['rel','IoU','render_rel','render_IoU','H','O','H_own','O_own']],5),sum(r['all'] for r in rows))
        totals.extend(rows)
    if not check:d.table(base/f'grades_{key}.csv',totals)
if __name__=='__main__':
    for k in sys.argv[1:]:
        if k[0]!='-':assess(k,'--check' in sys.argv)

