"""Post-screen stress. Reassemble 3492 metal edges and 16^3 dielectric, no retuning."""
from transfer import *
def main():
    t=d.clock();cases=witnesses()
    rows=[];oracle=[];timing=[];waves=[]
    n=16
    for arm in ['S1','Rm','S2']:
        g=SPEC['geom'][SPEC['mapping'][arm][0]]
        mine=[x for x in cases if x[0] in ('odd',arm)]+[('one',0,'fixed',ODD)]
        for f in h.FS:
            stamp=d.clock()
            box=d.Box(g,f,'fine')
            assert len(box.z)==3492
            sym=d.rel(box.z,box.z.T)
            m=fine.restrict(box,n,mask(n))
            del box
            c=cfg(arm,f)
            for src,dim,key,u in mine:
                if src=='one':xp,xm=extend(CENTER+R*u,n),extend(CENTER,n)
                else:xp,xm=(extend(CENTER+sgn*R*.5*u,n) for sgn in [+1,-1])
                v,_,audit,sp,sm,zp,zm,dz=secant(c,m,xp,xm,False)
                j,p,disc=max_codes(zp,zm,dz,f)
                oracle.append(dict(arm=arm,source=src,dim=dim,start=key,GHz=f,id=j,code=''.join(map(str,h.CODES[j])),
                                   unit_squared=p,d_plan_squared=la.norm(v)**2,
                                   max_subtraction_sigma=disc,vol_res=audit[0],max_zsym=max(audit[2:])))
                waves.append(np.stack([sp,sm,v.reshape(sp.shape)]))
            del m
            timing.append(dict(arm=arm,GHz=f,dof=3492,recip=sym,**d.runtime(stamp)))
            print(timing[-1],flush=True)
        for src,dim,key,u in mine:
            sub=[r for r in oracle if r['arm']==arm and r['source']==src and r['dim']==dim]
            assert len(sub)==4
            dst=np.sqrt(20*sum(r['unit_squared'] for r in sub))
            d0=np.sqrt(sum(r['d_plan_squared'] for r in sub))
            rows.append(dict(arm=arm,source=src,dim=dim,start=key,d_plan=d0,d_oracle=dst,correct_oracle=ndtr(dst/2)))
            print(rows[-1],flush=True)
        d.table(D/'metal.csv',rows);d.table(D/'metal_tones.csv',oracle);d.table(D/'metal_cost.csv',timing)
        np.savez_compressed(D/'metal.npz',wave=np.stack(waves))
    d.dump(D/'metal_total.json',d.runtime(t))
if __name__=='__main__':main()

