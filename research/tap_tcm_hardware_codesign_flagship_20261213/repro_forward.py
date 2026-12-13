from acquire import *
def check():
    f=3.;t=d.clock()
    a=d.Box(geo('S1'),f)
    x=truth('new')[0]
    z,r,s=fields(a,x,True)
    b=np.load(file('S1','main','new',f))
    delta=d.rel(z,b['z'])
    partial=d.rel(z-a.zp,b['z']-b['blank'])
    assert max(partial,delta)<1e-9
    d.dump(d.DATA/'independent_dyad.json',dict(f=f,total=delta,diff=partial,residual=max(r),sym=max(s),**d.runtime(t)))
if __name__=='__main__':check()
