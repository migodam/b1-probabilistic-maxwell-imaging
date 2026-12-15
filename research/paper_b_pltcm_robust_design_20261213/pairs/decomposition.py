"""Draw the three points F(0), F(+t), F(-t) in their exact whitened affine plane."""
from search import *
import csv

def main():
    t=d.clock()
    starts=np.load(D/'endpoints.npz')
    rows=[];out=[]
    for arm in ('S1','Rm','S2'):
        p=Problem(arm)
        for key in ('odd','dark'):
            idx=int(np.flatnonzero((starts['arm']==arm)&(starts['dim']==64)&(starts['start']==key))[0])
            u=starts['u0'][idx]
            vp,vm,xpm=[],[],[]
            for c,m in p.ms:
                s0=h.block(state(m,CENTER)[0],c)[0]
                sp=h.block(state(m,CENTER+.5*R*u)[0],c)[0]
                sm=h.block(state(m,CENTER-.5*R*u)[0],c)[0]
                w=np.sqrt(c[2])[:,None]/h.SIG
                vp.append(((sp-s0)*w).ravel())
                vm.append(((sm-s0)*w).ravel())
                xpm.append(np.stack([s0,sp,sm]))
            vp=d.real(np.concatenate(vp));vm=d.real(np.concatenate(vm))
            pnorm=la.norm(vp);mnorm=la.norm(vm)
            ds=la.norm(vp-vm)
            assert abs(ds-float(list(csv.DictReader((D/'starts.csv').open()))[idx]['d_initial']))<1.e-7
            x=(vp@vm)/pnorm
            y=la.norm(vm-(x/pnorm)*vp)
            rows.append(dict(arm=arm,direction=key,linear=la.norm(.5*R*(p.J@u)),d_plus=pnorm,d_minus=mnorm,d_sign=ds,
                             correct_sign=ndtr(ds*.5),x_minus=x,y_minus=y,even=la.norm(vp+vm)/2,odd=ds/2))
            out.append(np.stack(xpm))
    np.savez_compressed(D/'decomposition.npz',S=np.stack(out))
    d.table(D/'decomposition.csv',rows)
    d.dump(D/'decomposition_cost.json',d.runtime(t))
if __name__=='__main__':main()

