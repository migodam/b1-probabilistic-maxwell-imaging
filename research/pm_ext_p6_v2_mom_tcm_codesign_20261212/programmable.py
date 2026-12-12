"""Tangent-space updates of 20 reciprocal series circuits at fixed power and dwell."""
from orthogonal import *
def expand(cfg):
    xx=[]
    for f in cfg['fs']:
        xx.append((loads(cfg,f).imag-rest(f).imag).ravel())
    return np.stack(xx)
def exact(z,b,f,x):
    l=impedance(x,f);r=l.copy();r[:,hidden]=rest(f)
    Y=np.linalg.inv(z[None]+r[:,:,None]*I[None])
    B=-100*Y[:,active,:][:,:,hidden]
    t=l[:,hidden]-1j*rest(f).imag;g=(t-50)/(t+50)
    F=(B*g[:,None])@B.transpose(0,2,1);p=np.sum(abs(F)**2)
    u=F.conj()@B
    gB=2*u*g[:,None]
    gg=(u*B).sum(axis=1)
    g0=np.zeros_like(r.real)
    g0[:,hidden]=-(gg*100/(t+50)**2).imag/p
    g0[:,active]=((Y[:,active,:][:,:,active]@gB)*B).sum(axis=2).imag/p
    s,i=drive(z,l);v,j=drive(b,l)
    val=upper(v-s);q=np.sum(abs(val)**2)
    g1=np.zeros_like(s);g1[:,U[0],U[1]]=val.reshape(20,10).conj()
    dot=lambda J:np.sum(J*(J@g1),axis=2)
    g2=-.5*(dot(j)-dot(i)).imag/q
    return np.array([10*np.log10(p/F.size),10*np.log10(q/len(val))]),np.stack([g0.ravel(),g2.ravel()])*(20/np.log(10))
def tangent(grad,G):return grad-G.T@np.linalg.solve(G@G.T,G@grad)
def restore(row,x):
    f,_,_,z,b,goal=row
    for it in range(10):
        v,G=exact(z,b,f,x)
        if np.max(abs(goal-v))<2.e-7:return x,G
        dx=G.T@np.linalg.solve(G@G.T,goal-v)
        x=x+dx
        if np.max(abs(x))>600:return None,None
    return None,None
def optimize(c,T,steps=64,beta=.5,eta=.002):
    start=clock();fs=c['fs'];n=len(fs)
    rows=prepared(c);x=expand(c)
    def cost(X,gradient=True):
        r=[djac(z,B,f,u) for u,(f,z,B,*_) in zip(X,rows)]
        J=np.vstack([t[0] for t in r])
        A=real(J)/(np.sqrt(n)*SIG)
        loss,g,*_=value(A.T@A,T,beta,eta,True)
        if not gradient:return loss
        dj=2*J@g/(n*SIG**2)
        return loss,np.stack([t[1](d) for t,d in zip(r,np.vsplit(dj,n))])
    # Check both equality constraints and objective against random directional differences.
    u=np.random.default_rng(912).normal(size=x.shape)
    e=1.e-4;errors=[]
    gs=[]
    for (f,_,_,z,b,goal),t,a in zip(rows,x,u):
        y,G=exact(z,b,f,t)
        gs.append(G)
        assert np.max(abs(y-goal))<1.e-5
        fd=(echo(z,b,impedance(t+e*a,f),f)-echo(z,b,impedance(t-e*a,f),f))/(2*e)
        errors.append(np.max(abs(fd-G@a)))
    L,g=cost(x)
    errors.append(abs(float((g*u).sum())-(cost(x+e*u,False)-cost(x-e*u,False))/(2*e)))
    assert max(errors)<5.e-5,errors
    L0=L;alpha=8;tests=0
    for it in range(steps):
        L,g=cost(x)
        step=np.stack([-tangent(d,G) for d,G in zip(g,gs)])
        step/=np.max(abs(step))
        while True:
            tests+=1
            values=[restore(row,t+alpha*v) for row,t,v in zip(rows,x,step)]
            if all(v[0] is not None for v in values):
                y=np.stack([v[0] for v in values])
                l=cost(y,False)
                if l<L:
                    x=y;gs=[v[1] for v in values]
                    alpha=min(16,1.4*alpha)
                    break
            alpha*=.45
            if alpha<.001:break
        if alpha<.001:break
    cfg=dict(c,circuit={str(f):a.tolist() for f,a in zip(fs,x)})
    return cfg,dict(start=L0,end=cost(x,False),steps=it+1,probes=tests,maxgrad=max(errors),bound=np.max(abs(x)),**runtime(start))
def main():
    schemes=json.loads((DATA/'candidates_D.json').read_text())
    out={'baseline':schemes['baseline']};costs=[]
    _,B=panel(out['baseline'])
    for arm in ['mobile','original','combined']:
        cfg=schemes[arm];_,H=panel(cfg)
        # Equal aggregate importance to H3 and to the high-side tone after baseline normalization.
        sc=np.stack([B[1]/.01**2]*6+[B[3]/.002**2]*6+[H[0]/.01**2,H[2]/.01**2])
        a,s=optimize(cfg,sc)
        out[arm]=a
        costs.append(dict(arm=arm,**s))
        print(arm,s,compare(a,B),flush=True)
    table(DATA/'cost_E.csv',costs)
    table(DATA/'predicted_E.csv',[dict(run=k,**compare(v,B)) for k,v in out.items()])
    dump(DATA/'candidates_E.json',out)
if __name__=='__main__':main()
