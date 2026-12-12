"""Differentiate the actual complex propagation. Interpolate projected GN targets intrinsically."""
from intrinsic import *
import edge_run
def logmap(s,u):
    F=frame(s)
    q=np.linalg.solve(F,u-s)
    z=np.linalg.solve(F,q.T).T
    z=sym(np.linalg.solve(np.eye(len(s))-z@s.conj().T,z))
    a,d,v=np.linalg.svd(z)
    assert d[0]<1.+1e-7
    return F,sym((a*np.arctanh(d.clip(max=1-1e-14)))@v)
def attempt(s0,a,g,y,sigma,method,cap,reg=1/.06**2):
    start=times()
    s=s0.copy();n=len(s);delta=.75;mu=1.e-3;count=1;accepted=clip=limit=qr=0
    stop='cap';fresh=True
    def state(s,deriv=False):
        w=waves(s,a,g,deriv)
        d=w[0] if deriv else w
        v=np.r_[packed(d-y).ravel()/sigma,np.sqrt(reg)*packed(s-s0)]
        return (v,w[1]/sigma) if deriv else np.vdot(v,v).real
    loss=state(s)
    while count<cap:
        if fresh:
            r,J=state(s,True)
            FF=frame(s) if method!='ambient' else np.eye(n)
            B=basis(FF)
            A=np.vstack((J,np.sqrt(reg)*np.eye(len(B))))
            M=A@B
            H=M.conj().T@M;grad=M.conj().T@r
            scale=H.trace().real/len(B)
            if norm(grad)/np.sqrt(scale)<=1e-6*max(1.,np.sqrt(loss)):
                stop='scaled_gradient';break
            if method=='scaled':scale*=(1-norm(s,2)**2)**2
            fresh=False
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error',linalg.LinAlgWarning)
                dx=linalg.solve(H+mu*scale*np.eye(len(B)),-grad,assume_a='pos',check_finite=False)
        except (linalg.LinAlgWarning,np.linalg.LinAlgError):
            dx=linalg.lstsq(np.vstack((M,np.sqrt(mu*scale)*np.eye(len(B)))),
                       -np.r_[r,np.zeros(len(B))],lapack_driver='gelsy')[0];qr+=1
        u=sym(s+FF@matrix(dx,n)@FF.T)
        U,d,V=np.linalg.svd(u)
        if d[0]>1.-1.e-5:
            u=sym((U*d.clip(max=1.-1e-5))@V);clip+=1
        F,h=logmap(s,u)
        length=norm(h)
        binding=length>delta
        if binding:limit+=1
        v=move(s,F,h*min(1.,delta/max(1.e-16,length)))
        pred=r+A@packed(v-s)
        dec=loss-np.vdot(pred,pred).real
        val=state(v);count+=1
        rho=(loss-val)/dec if dec>0 else -np.inf
        if rho<.25:delta*=.25
        elif binding and rho>.75:delta=min(12.,delta*2)
        if rho>1.e-4:
            mu=max(1.e-12,mu*max(1/3,1-(2*min(1,rho)-1)**3))
            old=loss;loss=val;s=v;accepted+=1;fresh=True
            if old-loss<=1.e-9*max(1.,old):
                stop='relative_objective';break
        else:mu*=4
        if mu>1.e12:
            stop='damping_limit';break
    wall,cpu=elapsed(start)
    return s,dict(n=count,accepted=accepted,clip=clip,limit=limit,qr=qr,loss=loss,stop=stop,wall=wall,cpu=cpu)
def run():
    cases=read(edge_run.store/'cases.csv');out=[];bank={};checks=[]
    for row in cases:
        d=load(edge_run.store/'legal'/(row['id']+'.npz'))
        s=d['s0']
        for m in ['scaled','metric','ambient']:
            for cap in [12,80]:
                u,h=attempt(**d,method=m,cap=cap)
                F,Z=logmap(s,u)
                e=rel(move(s,F,Z),u);checks.append(e)
                assert e<1e-7 and norm(u,2)<1.
                bank[f"{row['id']}_{m}_{cap}"]=u
                out.append(dict(**row,method=m,cap=cap,logexp=e,**h))
    save(edge_run.store/'geodesic.npz',**bank)
    write(E/'geodesic_fit.csv',out)
    print(len(out),max(checks))
def score():
    bank=load(edge_run.store/'geodesic.npz');out=[]
    for row in read(E/'geodesic_fit.csv'):
        name=row['id']+'.npz'
        d,t=[load(edge_run.store/v/name) for v in ('legal','vault')]
        s=sym(t['s']);r=norm(s,2)
        u=bank[f"{row['id']}_{row['method']}_{row['cap']}"]
        so,z=canonical(u,s,d['a'])
        w=waves(u,d['a'],t['g'])
        if row['family']=='nist':w=w[:,0,1]
        out.append(dict(**row,orb=rel(so,s),raw=rel(u,s),held=rel(w,t['w']),boundary=abs(norm(u,2)-r)))
    write(E/'edge3.csv',out)
if __name__=='__main__':run();score()
