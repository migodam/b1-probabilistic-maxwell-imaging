"""Dimension-64 algebraic unit tests independent of CUDA and of measurement inputs."""
import ast, inspect, json
from pathlib import Path
from types import SimpleNamespace as Obj
import numpy as np
D=Path(__file__).resolve().parent
def functions():
    f=D/'prior2.py'
    tree=ast.parse(f.read_text())
    allowed={'grouping','source_diagonal','tv_terms'}
    tree.body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in allowed]
    assert len(tree.body)==len(allowed)
    scope=dict(cp=np,np=np)
    exec(compile(tree,str(f),'exec'),scope)
    return Obj(**{k:scope[k] for k in allowed})
def forward(rng):
    f=D/'forward2.py'
    tree=ast.parse(f.read_text())
    tree.body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='histories']
    assert len(tree.body)==1
    scope=dict(cp=np,np=np,norm=np.linalg.norm,host=np.asarray,LIMIT=400,DIVERGED=1.e8)
    exec(compile(tree,str(f),'exec'),scope)
    n=12
    def complex_random(m):return rng.normal(size=m)+1j*rng.normal(size=m)
    z=complex_random((n,n))
    A=.018*(z+z.T)+.17j*np.eye(n)
    I=np.eye(n)
    X=rng.uniform(.01,.7,size=n)
    H=.15*complex_random((4,n))
    E=complex_random(n)
    J=np.linalg.solve(I-X[:,None]*A,X*E)
    y=H@J
    zero=np.zeros(n,dtype=complex)
    results=[]
    for d in (0.,.14):
        extra={}
        residual,output,last=scope['histories'](A,X,H,E,J,d,extra)
        G=A-1j*d*(H.T@H);e=E+1j*d*H.T@y
        S=np.diag((1+1j*X)/(1-1j*X))
        U=(G-1j*I)@np.linalg.inv(G+1j*I)
        q=np.diag(X/(1+.6*X))
        methods=[(X[:,None]*G,X*e,I),(q@(G+.6*I),q@e,I),(.5*(I+S@U),.5*(S-I)@e,G+1j*I)]
        err=0.
        for i,(F,b,Q) in enumerate(methods):
            p=zero.copy()
            for step in range(12):
                curr=np.linalg.solve(Q,p)
                err=max(err,float(np.linalg.norm(output[i,step]-H@curr)/np.linalg.norm(y)))
                p=F@p+b
        worst=float(residual[:,-1].max())
        assert err<1.e-12 and worst<1.e-11
        results.append(dict(d=d,explicit_max_error=err,stationary_error=worst,**extra))
    return results

def test(seed=20261212):
    f=functions()
    rng=np.random.default_rng(seed)
    def z(shape):return rng.normal(size=shape)+1j*rng.normal(size=shape)
    n=4
    x=rng.random(n**3)
    h=rng.normal(size=n**3)
    h/=np.linalg.norm(h)
    e=1e-5
    width=.085
    value,M=f.tv_terms(x,width,np)
    grad=M(x)
    numerical=(f.tv_terms(x+e*h,width,np)[0]-f.tv_terms(x-e*h,width,np)[0])/(2*e)
    tv_rel=abs(h@grad-numerical)/max(abs(numerical),1e-15)
    assert tv_rel<1e-7
    cert=[]
    for _ in range(25):
        d=rng.normal(size=x.size)
        test=f.tv_terms(x+d,width,np)[0]
        cert.append(float(value+d@grad+.5*d@M(d)-test))
    assert min(cert)>0
    tx=np.array([(6000,40*a,30+15*p) for a in range(9) for p in range(9)])
    gp=f.grouping(tx)
    assert np.all(np.bincount(gp)==9)
    rows=[];ref=np.zeros((9,n**3))
    for _ in range(3):
        m=8
        H=z((m,n**3*3));E=z((81,n**3*3))
        r=z((m,81))
        r[rng.random((m,81))<.2]=0
        w=.48/81
        rows.append(Obj(res=r,s=Obj(E=E,R=H),b=Obj(gp=np.eye(9)[gp].T),n=n,w=w))
        for s,k in enumerate(gp):
            tangent=(H*E[s]).reshape(m,-1,3).sum(axis=2)
            ref[k]+=(tangent.conj().T@r[:,s]).real*w
    out=dict(seed=seed,tv_gradient_rel=tv_rel,majorant_gap_min=min(cert))
    for k in (9,7):
        sel=np.arange(9) if k==9 else np.array([0,2,3,4,6,7,8])
        g=ref[sel]
        a=1.7
        spread,total=f.source_diagonal(rows,a,k)
        centered=g-g.mean(axis=0)
        d=np.linalg.norm(centered,axis=0)
        relative=float(np.linalg.norm(d-spread*a)/np.linalg.norm(d))
        grad_diff=float(np.linalg.norm(total-g.sum(axis=0))/np.linalg.norm(total))
        print('Actual float32 accumulation',k,relative,grad_diff)
        assert relative<1e-6 and grad_diff<1e-6
        ratios=[]
        for _ in range(100):
            p=rng.normal(size=n**3)
            ratios.append(float(np.linalg.norm(centered@p)**2/(d.sum()*np.dot(d,p**2))))
        assert max(ratios)<1.
        out[str(k)]=dict(dispersion_rel=relative,source_sum_rel=grad_diff,max_variance_ratio=max(ratios))
    out['forward']=forward(rng)
    return out
if __name__=='__main__':
    out=test();print(out)
    (D/'evidence'/'math.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
