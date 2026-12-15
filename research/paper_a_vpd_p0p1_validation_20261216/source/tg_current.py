"""Batched PyTorch realization of currents.solve.  No decoder or holdout inputs.

One batch entry is one independent material, not one source. Tensor dtypes are
float64 and complex128. The optional mixed=True changes only the two large
Green products in each PR step; re-anchoring and TSVD stay in complex128.
"""
from __future__ import annotations

import torch


def _pow(u):
    return torch.view_as_real(u).square().sum(dim=(-3,-1)).unsqueeze(-2)


def _dot(u,v):
    return (torch.view_as_real(u)*torch.view_as_real(v)).sum(dim=(-3,-1)).unsqueeze(-2)


def _ratio(a,b,default=0.):
    return torch.where(b>0,a/b,default)


def _sum(z):
    return z.sum((1,2,3))


def _v(z):
    return z[:,None,None,None]


def _x3(x):
    return x.repeat_interleave(3,dim=1)[:,None,:,None]


def _mul(A,x):
    # Reuse a shared Green matrix for every specimen as one wide multi-RHS GEMM.
    if A.size(0)==1 and x.size(0)>1:
        X=x.permute(1,2,0,3).flatten(2)
        return (A[0]@X).unflatten(-1,(x.size(0),x.size(-1))).permute(2,0,1,3)
    return A @ x


def _dpcs(H,Y,noise):
    U,s,Vh=torch.linalg.svd(H,full_matrices=False)
    tol=noise.clamp_min(torch.finfo(s.dtype).eps*max(H.shape[-2:]))
    keep=s>s[...,:1]*tol[:,None,None]
    Vh=Vh*keep[...,None]
    V=Vh.mH
    qd=V @ ((_mul(U.mH,Y))*torch.where(keep,s.reciprocal(),0.)[...,None])
    def project(g):
        return g - V @ (Vh @ g)
    return qd,project


def _cie_weight(power,ns):
    cutoff=(power.amax((1,2,3),keepdim=True)*1.e-24).clamp_min(1.e-300)
    return (ns*torch.maximum(power,cutoff)).reciprocal()


def _material(q,E,x,beta,lambda2,ws,penalty,scales):
    # beta,lambda2 both (batch,1); ws may have one entry or one per illumination.
    b,n=x.shape
    z=E+_v(beta[:,0])*q
    def pool(u,v):
        r=(torch.view_as_real(u)*torch.view_as_real(v))*ws[...,None]
        return r.reshape(b,E.shape[1],n,-1).sum((1,3))*lambda2
    aa=pool(z,z)
    ab=pool(z,q)
    u0=x/(1.+beta*x)
    upper=12./(1.+12.*beta)
    opt=torch.minimum(_ratio(ab,aa,u0).clamp_min(0.),upper)
    raw=(opt/(1.-beta*opt)).clamp(0.,12.)
    if penalty is None:
        return raw,x.new_zeros(b)
    # One launch group for all candidate step lengths. No test across specimens.
    def assess(y):
        val,grad=penalty(y.reshape(-1,n))
        inv=(1.+beta*y).reciprocal()
        u=y*inv
        val=val.reshape(*y.shape[:-1],1)
        f=((u-opt)*(aa*(u+opt)-2.*ab)).sum(-1,keepdim=True)+val
        grad=2.*(aa*u-ab)*inv.square()+grad.reshape_as(y)
        return y,f,grad,2.*aa*inv.square().square(),val
    both=assess(torch.stack((raw,x)))
    a=both[1][0]<=both[1][1]
    cur=[torch.where(a,d[0],d[1]) for d in both]
    live=torch.ones_like(a)
    for _ in range(2):
        y,f,grad,h,reg=cur
        low=(h.amax(-1,keepdim=True)*1.e-5).clamp_min(1.e-20)
        p=(y-grad/torch.maximum(h,low)).clamp(0.,12.)-y
        slope=(p*grad).sum(-1,keepdim=True)
        trial=assess(y+scales*p)
        good=trial[1] <= f+1.e-4*scales*slope
        live=live & (slope < -1.e-17) & good.any(0)
        first=good.to(torch.int32).argmax(0,keepdim=True)
        cur=[torch.where(live,t.gather(0,first.expand_as(c[None]))[0],c)
             for t,c in zip(trial,cur)]
    return cur[0].clamp(0.,12.),cur[4][:,0]


def _decode(status):
    words=('active','limit','coefficient','stationary')
    return ['+'.join(f'{j+1}={words[int(code)]}@{int(k)}' for j,(code,k) in enumerate(row))
            for row in status]


@torch.no_grad()
def solve(method,G,B,Y,alpha,x0,penalty,emit,nsteps,noise_relative=0.,csi_bp=True,
          mixed=False):
    """Shapes G=(b|1,f,3n,3n), B=(b|1,f,3n,m), Y=(b,f,m,m), x0=(b,n).

    Penalty accepts any leading batch length. Emit receives the integer maximum
    active stage, a common iteration count, a real (b,n) tensor and a real
    (b,) objective in the order emit(x,stage,k,aux). Returns one string per
    case with its own actual stage end steps. Do not catch TimeoutError here.
    """
    name=method.upper()
    cie=name=='CIE'
    bs,n=x0.shape
    f,m=Y.size(1),Y.size(-1)
    if (name not in ('CIE','CSI') or int(nsteps)<1+int(cie) or
        Y.shape!=(bs,f,m,m) or G.size(0) not in (1,bs) or B.size(0) not in (1,bs)
        or G.shape[1:]!=(f,3*n,3*n) or B.shape[1:]!=(f,3*n,m)
        or alpha.numel()!=f):
        raise ValueError("Expected batched G, B, square Y, known frequency law and a positive step cap")
    nsteps=int(nsteps)
    dev=Y.device
    x=x0.to(dtype=torch.float64,device=dev).clone()
    a=alpha.to(dtype=torch.complex128,device=dev).reshape(1,f,1,1)
    G,B,Y=(u.to(dtype=torch.complex128,device=dev) for u in (G,B,Y))
    noise=torch.as_tensor(noise_relative,dtype=x.dtype,device=dev).reshape(-1).expand(bs)
    if bool((x<0).any() | (x>12).any() | (noise<0).any()):
        raise ValueError("Invalid contrast or noise amplitude")
    scales=x.new_tensor([1.,.25,.0625,.015625,.00390625,.0009765625])[:,None,None]
    H,K=B.transpose(-1,-2)*a,G*a
    Gop=K.to(torch.complex64) if mixed else K
    def green(u,adj=False):
        A=Gop.mH if adj else Gop
        if mixed:
            return _mul(A,u.to(torch.complex64)).to(u.dtype)
        return _mul(A,u)
    if cie:
        qd,project=_dpcs(H,Y,noise)
        q=qd.clone()
        wd,ws=_cie_weight(_pow(Y),m*f),_cie_weight(_pow(B),m*f)
    else:
        g=_mul(H.mH,Y)
        q=g*_ratio(_pow(g),_pow(_mul(H,g)))
        qd=torch.zeros_like(q)
        wd=_v(_sum(_pow(Y)).clamp_min(1.e-300).reciprocal())
        floor=_v((_sum(_pow(B))*1.e-18).clamp_min(1.e-300))
        def sw(x3):
            return torch.maximum(_v(_sum(_pow(x3*B))),floor).reciprocal()
        ws=sw(_x3(x))
    E=B+_mul(K,q)
    d=_mul(H,q)-Y
    beta=x.new_full((bs,1),6. if cie else 0.)
    one=torch.ones_like(beta)
    if not cie and csi_bp:
        x,reg=_material(q,E,x,beta,one,ws,penalty,scales)
        aux=_sum(wd*_pow(d))+_sum(ws*_pow(q-_x3(x)*E))+reg
        if not bool(torch.isfinite(aux).all()):
            raise FloatingPointError("Nonfinite BP objective")
        emit(x.clone(),0,0,aux)

    # No process-level condition in the PR loop except at the audit cadence.
    live=torch.ones(bs,dtype=torch.bool,device=dev)
    first=live.clone() if cie else torch.zeros_like(live)
    reset=live
    status=torch.zeros((bs,2 if cie else 1,2),dtype=torch.long,device=dev)
    stored=x.new_zeros(bs)
    history=None
    pending=[]
    for k in range(1,nsteps+1):
        x3=_x3(x)
        if cie:
            w=_v(beta[:,0])/(1.+_v(beta[:,0])*x3)
        else:
            w=1.
            ws=sw(x3)
        z=(q-x3*E)*(w*w*ws)
        g=_mul(H.mH,wd*d)+z-green(x3*z,True)
        if cie:
            g=project(g)
        p=-g
        if history is not None:
            og,op=history
            factor=_ratio(_dot(g,g-og),_pow(og)).clamp_min(0.)
            trial=op*factor-g
            p=torch.where((_dot(g,trial)<0.) & ~_v(reset),trial,p)
        history=(g,p)
        dE=green(p)
        dd=_mul(H,p)
        cv=wd*_pow(dd)+ws*_pow(w*(p-x3*dE))
        step=torch.where(_v(live),_ratio(-_dot(g,p),cv),0.)
        dq=p*step
        num,den=_pow(dq),_pow(q-qd)
        change=torch.where(den>0,num/den,torch.where(num>0,torch.inf,0.)).mean((1,2,3)).sqrt()
        q=q+dq
        E=E+dE*step
        d=d+dd*step
        if k%32==0:
            if cie:
                q=qd+project(q-qd)
            E,d=B+_mul(K,q),_mul(H,q)-Y
        y,reg=_material(q,E,x,beta,beta.square() if cie else one,ws,penalty,scales)
        same=(change==0.) & (x==y).all(1)
        gate=((change<.001) & (change>0.)) if cie else torch.zeros_like(live)
        end=live & (gate | same | (first & (k==nsteps//2)) | (k==nsteps))
        x=torch.where(live[:,None],y,x)
        stage=1+(~first).any().long() if cie else first.new_ones((),dtype=torch.long)
        wout=_v(beta[:,0])/(1.+_v(beta[:,0])*_x3(x)) if cie else 1.
        aux=_sum(wd*_pow(d))+_sum(ws*_pow(wout*(q-_x3(x)*E)))+reg
        stored=torch.where(live,aux,stored)
        status_code=1+gate.long()+2*same.long()
        mark=torch.stack((status_code,torch.full_like(status_code,k)),1)
        if cie:
            status[:,0]=torch.where((end&first)[:,None],mark,status[:,0])
        status[:,-1]=torch.where((end&~first)[:,None],mark,status[:,-1])
        reset=end&first
        live=live & (~end | first)
        first=first&~end
        if cie:
            beta=torch.where(reset[:,None],one,beta)
        check=(k==1 or k%4==0 or k==nsteps)
        flags=torch.stack((stage,end.any(),live.any(),torch.isfinite(stored).all()))
        pending.append((k,x,stored,flags,end))
        if not check:
            continue
        decisions=torch.stack([a[3] for a in pending]).tolist()
        for (j,trial_x,value,_,ended),(st,done,active,good) in zip(pending,decisions):
            if not good:
                raise FloatingPointError("Nonfinite auxiliary objective")
            if j==k:
                public_x,public_aux=trial_x,value
            elif done:
                # An off-cycle stage end must not add a selectable candidate
                # for an unrelated specimen in the same batch. Step 1 is public.
                public_x=torch.where(ended[:,None],trial_x,public_x)
                public_aux=torch.where(ended,value,public_aux)
            if j==k or done:
                emit(public_x.clone(),int(st),j,public_aux.clone())
            if not active:
                return _decode(status.tolist())
        pending.clear()
    return _decode(status.tolist())



def selftest(device='cpu',cavity=False):
    """Tiny paired arithmetic checks. No benchmark data, no generated files."""
    import numpy as np
    import currents as ref
    torch.set_num_threads(1)
    def T(v):
        return torch.as_tensor(v,device=device)
    def np_tv(x):
        d=np.diff(x)
        h=np.hypot(.05,d)
        return .0001*(h-.05).sum(),-.0001*np.diff(np.r_[0.,d/h,0.])
    def tv(x):
        d=x.diff(dim=-1)
        h=(d.square()+.05**2).sqrt()
        g=-.0001*torch.nn.functional.pad(d/h,(1,1)).diff(dim=-1)
        return .0001*(h-.05).sum(-1),g
    def check(name,G,B,Y,a,nstep,reg=True,bp=True,mixed=False,cavity=False):
        b=len(Y)
        x=np.full((b,G.shape[-1]//3),.025)
        noise=np.resize([0.,.001,.01] if cavity else [0.,.15,.35,.001],b)
        snapshots={}
        def emit(z,stage,k,value):
            assert isinstance(stage,int) and isinstance(k,int)
            assert z.shape==x.shape and value.shape==(b,) and not z.requires_grad
            assert not snapshots or max(snapshots)<k
            snapshots[k]=(z.cpu().numpy(),value.cpu().numpy())
        out=solve(name,T(G),T(B),T(Y),T(a),T(x),tv if reg else None,emit,nstep,
                  T(noise),bp,mixed)
        peak=loss=0.
        count=0
        for i,row in enumerate(out):
            def save(z,stage,k,value):
                nonlocal peak,loss,count
                assert k in snapshots
                v,f=snapshots[k]
                peak=max(peak,np.max(np.abs(v[i]-z)))
                loss=max(loss,abs(f[i]-value)/max(1.,abs(value)))
                count+=1
            expected=ref.solve(name,G[i%len(G)],B[i%len(B)],Y[i],a,x[i],
                               np_tv if reg else None,save,nstep,noise[i],bp)
            assert expected=='+'.join(t.split('=')[1].split('@')[0] for t in row.split('+'))
            ends=[int(t.split('@')[-1]) for t in row.split('+')]
            for k,(z,v) in snapshots.items():
                if k not in ends and k>1 and (k%4 or k>ends[-1]):
                    assert np.array_equal(z[i],prev_z) and v[i]==prev_v
                prev_z,prev_v=z[i],v[i]
        print(name,'bp',bp,'mixed',mixed,'batch',b,'checks',count,
              'dx',float(peak),'daux',float(loss),'stops',out)
        if not mixed and not (cavity and nstep>32):
            assert peak<5.e-5 and loss<1.e-6
    g,b,y,a,xt,predict=ref._example(4.,20261213)
    obs=np.stack([y,predict(.75*xt),predict(xt+.22)])
    check('CIE',g[None],b[None],obs[:1],a,120,False)
    check('CIE',g[None],b[None],obs,a,120)
    check('CSI',g[None],b[None],obs,a,36)
    check('CSI',g[None],b[None],obs,a,36,bp=False)
    samples=[ref._example(1.+i/8,4520+i) for i in range(12)]
    G,B,Y=[np.stack(z) for z in list(zip(*samples))[:3]]
    check('CIE',G,B,Y,a,36)
    check('CSI',G,B,Y,a,36)
    check('CIE',G[:1],B[:8],Y[:8],a,36)
    check('CSI',G[:8],B[:1],Y[:8],a,36)
    for method in ('CIE','CSI'):
        check(method,g[None],b[None],obs,a,32,mixed=True)
    if cavity:
        import field
        f=field.F[:2]
        core=field.build(n=2,f=f)
        alpha=field.loss(f)
        gg=np.stack([c[0] for c in core])
        bb=np.stack([c[1][:,:16] for c in core])
        empty=field.empty(core)[:,:16]
        def forward(x):
            return np.stack([field.solve(c,x,u)[0] for c,u in zip(core,alpha)])[:,:16]-empty
        obs=np.stack([forward(np.arange(1.,9.)*s) for s in (.75,1.,1.25)])
        print('PEC arithmetic checks, 2^3 cells, two frequencies')
        for steps in (32,120):
            for method in ('CIE','CSI'):
                for mixed in (False,True):
                    check(method,gg[None],bb[None],obs,alpha,steps,mixed=mixed,cavity=True)
    def timeout(*_):
        raise TimeoutError
    try:
        solve('CIE',T(G[:1]),T(B[:1]),T(Y[:1]),T(a),T(np.full((1,8),.025)),None,timeout,8)
    except TimeoutError:
        pass
    else:
        raise AssertionError('timeout was swallowed')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=selftest.__doc__)
    parser.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    parser.add_argument('--cavity',action='store_true',help='include the tiny two-frequency PEC check')
    args=parser.parse_args()
    selftest(args.device,args.cavity)
