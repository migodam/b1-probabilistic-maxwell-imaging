"""Analytic critical damping vs reference impedance and finite-step norm."""
from modal import *
def solve_case(q,x,y):
    g0,b,c,z,u,g,poles,err=model('mixed',q,y)
    t,r,_=maps(g,x,'CIE')
    a=.2; d=.5/q; l=y/(1+R0*y)
    d0=a*a+d*d+d*l
    if l<=2*a:
        re=np.sqrt(max(0,a*a-(l/2)**2))
        mag=np.sqrt(BETA**2+(SCALE*SCALE+2*BETA*SCALE*re)/d0)
        mag0=SCALE/np.sqrt(d0)
    else:
        mag0=SCALE/(d+l/2-np.sqrt((l/2)**2-a*a))
        mag=np.hypot(BETA,mag0)
    exact=x*mag/(1+BETA*x)
    bound=SCALE/(np.hypot(a,d+l/2)-l/2)
    assert abs(mag0-rad(g))<1e-6 and abs(exact-rad(t))<1e-6
    assert abs(norm(g,2)-bound)<2e-12
    return t,dict(q=q,chi=x,y=y,linewidth=l,rho=rad(t),rho_exact=exact,
                  norm_g=norm(g,2),norm_g_exact=bound,born=rad(g*x),sigma=norm(t,2))
def run():
    rows=[];hist=[];near=[]
    for q in QSET:
        for x in range(1,11):
            for y in np.unique(np.r_[np.linspace(0,4,81),4/9]):
                t,row=solve_case(q,x,y)
                if y in (0.,4/9,1.,4.):
                    power=I
                    norms=[1.]
                    for j in range(1,2001):
                        power=t@power
                        v=norm(power,2)
                        norms.append(v)
                        if j<=50 or j%10==0 or v<1e-8 or v>1e8:
                            hist.append(dict(q=q,chi=x,y=y,step=j,sigma=v))
                        if v<1e-8 or v>1e8:break
                    row.update(steps=j,reason='converged' if v<1e-8 else 'growth' if v>1e8 else 'cap',
                               peak=max(norms),peak_step=int(np.argmax(norms)),final=v)
                rows.append(row)
            best=min(rows[-82:],key=lambda r:r['rho_exact'])
            assert abs(best['y']-4/9)<1e-10
        for eps in [0.,1.e-4,.001,.01,.03,.1,.2,.4]:
            # An isolated, orthogonally coupled nearly dark resonator.
            for x in (1,5,10):
                for y in [0.,1.,4.]:
                    width=.5/q+eps**2*y/(1+R0*y)
                    z=1j*SCALE/width
                    near.append(dict(q=q,chi=x,y=y,coupling=eps,pole_halfwidth=width,norm_g=abs(z),
                                   born=abs(z*x),cie=abs((z+BETA)*x/(1+BETA*x)),
                                   critical_coupling_at_y4=np.sqrt(max(0,(SCALE/np.sqrt(1/x**2+2*BETA/x)-.5/q)/2))))
    store('mixed_exact',rows);store('mixed_trace',hist);store('near_dark',near)
    # In a dark resonator the experimenter's two drives can be completely misleading.
    dual=[]
    for kind in ('bright','dark'):
        for arm in ('CIE','PS-CIE','PR','P-PR','DR','P-DR'):
            y=4 if arm in ('PS-CIE','P-PR','P-DR') else 0
            g0,b,c,z,u,g,_,_=model(kind,500,y)
            t,h,v=maps(g,10,arm)
            for mode,e in [('ports',b),('body',I)]:
                z0=e*0
                for j in range(2001):
                    current=v@z0
                    err=(norm(current-10*(e+g@current),axis=0)/norm(10*e,axis=0)).max()
                    if j<=60 or j%10==0 or err<1e-8 or err>=1e8:
                        dual.append(dict(kind=kind,arm=arm,mode=mode,step=j,error=err))
                    if err<1e-8 or err>=1e8:break
                    z0=t@z0+h@e
    store('drive_trace',dual)
if __name__=='__main__':run()
