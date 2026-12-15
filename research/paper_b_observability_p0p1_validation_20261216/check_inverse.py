"""Verification at known calibration states only. No unknown y needed."""
from study import *
from estimate import Bilateral,Soft,setup,damp,expanded
def check(n):
    t=d.clock();m,c,uv,_=setup(n)
    y=[]
    for z,cf in zip(m,c):
        y.append(h.block(v.wave(z,d.ball(8))[0],cf)[0]-h.block(z[0],cf)[0])
    args=(m,c,dict(y=np.array(y)[None]),0,'empty',n)
    q=v.Raw(*args);s=Soft(q,uv)
    x=d.ball(8)*.58;u=d.ball(8)*(np.sin(np.arange(512)*.49)+.2)
    tests={}
    for how,p in [('direct',q),('soft',s),('VPD',Bilateral(*args,delta=4.))]:
        eps=1.e-5
        j,r,*_=p.evaluate(x)
        dy=(p.evaluate(x+eps*u)[1]-p.evaluate(x-eps*u)[1])/(2*eps)
        tests[how]=d.rel(j@u,dy)
        if how=='VPD':
            S=expanded(p.s0+p.evaluate(x)[3]*h.SIG/np.sqrt(np.stack([cc[2] for cc in c]))[:,:,None]+p.y)
            U=p.meas
            T=lambda z:1j*(np.eye(4)+z.conj())/2
            transformed=lambda z:np.linalg.solve(np.eye(4)-4j*T(z),T(z))
            tests['map']=d.rel(damp(S,4)@(S-U)@damp(U,4),((transformed(S)-transformed(U))*(2/1j)).conj())
    B=np.load(WORK/'nominal'/(label(n)+'.npz'))['B']
    U,V=uv;w=lambda y:y-V@(U.T@y)
    r=q.evaluate(x)[1];rr=w(w(r));tests['covariance']=d.rel(rr+B@(B.T@rr)/3,r)
    tests['zero_delta']=d.rel(Bilateral(*args,delta=0.).evaluate(x)[1],r)
    assert max(tests.values())<1.e-5,tests
    return dict(layout=n,**tests,**d.runtime(t))
if __name__=='__main__':
    record('inverse_checks.csv',[check(n) for n in LAYOUTS])
