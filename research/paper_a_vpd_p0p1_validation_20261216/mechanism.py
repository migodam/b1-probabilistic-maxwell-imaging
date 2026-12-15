"""Analytic identities and offline initial-direction measurements."""
from cases import *
from design import set_box,L0,L1,fld,freq,R,IX
from score import write
from time import perf_counter
import numpy as np, json, sys
from numpy.linalg import norm
def load(z,h):
    I=np.eye(z.shape[-1])
    L=np.linalg.inv(I-1j*h*z)
    return L@z,L
def rel(x,y):return norm(x-y)/norm(y)
def mesh():
    cert=[]; error=[]; start=perf_counter()
    for b in ['II','III']:
        ix=IX[b][:-1]
        for i in range(1,7):
            with np.load(offline('yee',i)) as z:
                Z=z['nom'][ix,:16]
                U=Z+z['T'][ix,:16]-z['T0'][ix,:16]
            with np.load(offline('y60',i)) as z:
                V=Z+z['T'][ix,:16]-z['T0'][ix,:16]
            for h in (0,.25,.5,1,1.5,3,6,12):
                A,P=load(U,h);B,Q=load(V,h);C,K=load(Z,h)
                d=U-V
                a=.00001
                deriv=(load(U+a*d,h)[0]-load(U-a*d,h)[0])/(2*a)
                r=rel(A-B,P@d@Q);e=rel(deriv,P@d@P)
                cert.append(dict(object=iid('yee',i),band=b,delta=h,identity=r,derivative=e,
                            roundtrip=rel(load(A,-h)[0],U)))
                assert max(r,e)<1.e-6
                # Same normalization as the inverse's equal-tone objective.
                w=1/norm(A-C,axis=(-2,-1))
                error.append(dict(object=iid('yee',i),band=b,delta=h,raw=norm(d)/norm(U-Z),
                    adjusted=norm(A-B)/norm(A-C),tone_weighted=np.sqrt(np.mean((norm(A-B,axis=(-2,-1))*w)**2)),
                    max_tone=(norm(A-B,axis=(-2,-1))*w).max(),left_norm=np.linalg.norm(P,2,axis=(1,2)).max()))
    write('math_vpd',cert);write('yee_transformed_data',error)
    print('mesh seconds',perf_counter()-start,flush=True)
def directions(g):
    start=perf_counter()
    import local as ref
    from types import SimpleNamespace
    from objects3 import project
    tags=['yie'] if g=='YI' else ['twin'] if g=='E0' else ['yee'] if g=='Y' else ['long'] if g=='E' else ['y60'] if g=='Y60' else [s for s in TAGS if pool(s)=='H']
    assert all(fit(k,m).exists() for a in tags for k in cases(a) for m in arms(a))
    L=L1 if g=='E' else L0;set_box(L);ref.fc=freq(L)
    rows=[]; cert=[];n=8
    for b,j0 in IX.items():
        f=ref.fc*R[j0[:-1]]
        core=fld.build(8,300,f=f)
        T0=fld.empty(core)[:,:16]
        vs=[fld.solve(c,np.full(n**3,.025),a) for c,a in zip(core,fld.loss(f))]
        w=np.array([v[1] for v in vs])
        T=np.array([v[0][:16] for v in vs])
        residual=max(v[3] for v in vs)
        del vs,core
        assert residual<1.e-7
        sy=SimpleNamespace(alpha=ref.ct(fld.loss(f)[None,:,None,None]),D=ref.ct(T0[None]),f=f)
        st=SimpleNamespace(T=ref.ct(T[None]),W=ref.ct(w[None]),sys=sy)
        for tag in tags:
            for c in modes(tag):
                for i in range(1,7):
                    k=f'{tag}_{b}_{c}_{(i-1)//3}';a=(i-1)%3
                    with np.load(obs(k)) as z:S=z['S'][a]
                    with np.load(FOLD/'offline'/(iid(tag,i)+'.npz')) as z:
                        dx=project(z['x'],8).ravel()-.025
                    U=(S-fld.ZERO*np.eye(16))/fld.GAIN
                    U=(U+U.swapaxes(1,2))*.5
                    peak=json.loads(fit(k,'Probe').with_suffix('.json').read_text())['peak'][a]
                    # Only the additive acquisition-noise radius. Does not cover device or grid bias.
                    with np.load(offline(tag,i)) as z:
                        eps=.001*norm((z['T']-z['T0'])[j0[:-1],:16])
                    for h in sorted(set([0.,12.,peak])):
                        for fixed in ([False,True] if h==12 else [False]):
                            ds=ref.diagnosis(st,S,dx,eps,U,h,fixed)
                            for v in ds:
                                rows.append(dict(object=iid(tag,i),instrument=tag,input=c,band=b,
                                           peak=peak,estimate='Fixed' if fixed else 'Dynamic',**v))
                    if tag in ['yee','y60']:
                        Y=U
                        B0=T0
                        A,Lx=load(T,12);C,Lu=load(Y,12)
                        C0=load(B0,12)[0]
                        cert.append(dict(object=iid(tag,i),band=b,initial_residual=rel(A-C,Lx@(T-Y)@Lu),
                                    forward_max=residual,denom=norm(C0-C)))
                    if tag=='yee':
                        with np.load(offline('yee',i)) as z:
                            U0=T0+(z['T']-z['T0'])[j0[:-1],:16]
                        with np.load(offline('y60',i)) as z:
                            V0=T0+(z['T']-z['T0'])[j0[:-1],:16]
                        p=load(T,12)[1];q=load(U0,12)[1]
                        A0=load(U0,12)[0];B1=load(V0,12)[0]
                        scale=1/norm(A0-C0,axis=(-2,-1))
                        for lab,u in [('dynamic',A0-B1),('fixed',p@(U0-V0)@q)]:
                            cert[-1][lab+'_mesh_shift']=np.sqrt(np.mean((scale*norm(u,axis=(-2,-1)))**2))
        print('directions',g,b,perf_counter()-start,flush=True)
    write(g+'_directions',rows)
    if cert:write(g+'_initial_checks',cert)
    print('directions done',g,perf_counter()-start,flush=True)
if __name__=='__main__':
    for key in sys.argv[1:] or ['mesh','Y','Y60','E','E0','H','YI']:
        mesh() if key=='mesh' else directions(key)
