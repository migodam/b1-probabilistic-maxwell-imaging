"""Stage 2. No field, bare DUT, parent fitting code or held-wave data are imported."""
from common_em import *
from numpy.linalg import inv,norm,solve,cond,svd
from time import perf_counter,process_time
import argparse

I=np.eye(2);Z=np.zeros((2,2));J=np.block([[Z,I],[-I,Z]])
IDX=np.triu_indices(2)


def sym(x):return .5*(x+x.swapaxes(-1,-2))


def wave(M,Y):
    return (M[:2,:2]@Y+M[:2,2:])@inv(M[2:,:2]@Y+M[2:,2:])


def decode(M,W):
    return solve(M[:2,:2]-W@M[2:,:2],W@M[2:,2:]-M[:2,2:])


def full_seed(y,w):
    A=np.vstack([np.hstack([np.kron(I,v.T),np.eye(4),-np.kron(z,v.T),-np.kron(z,I)])
                 for v,z in zip(y,w,strict=True)])
    _,sig,Vh=svd(A,full_matrices=False)
    a,b,c,d=Vh[-1].conj().reshape(4,2,2)
    return np.block([[a,b],[c,d]]),sig


def reciprocal_projection(M):
    # The homogeneous scalar cancels for a and q. k is fixed up to a common sign.
    mu=np.trace(J.T@M.T@J@M)/4
    G=inv(M[2:,:2]);a=sym(M[:2,:2]@G);q=sym(G@M[2:,2:])
    k=np.sqrt(-mu)*G.T
    c=inv(k.T)
    return np.sqrt(2.)*np.block([[a@c,a@c@q+k],[c,c@q]])


def generators():
    E=[]
    for i,j in zip(*np.triu_indices(4)):
        z=np.zeros((4,4));z[i,j]=z[j,i]=1. if i==j else 1./np.sqrt(2.)
        E.append(z)
    return np.stack(E)


H=generators()
def tangent(M,y):
    E=np.sqrt(2.)*np.concatenate([y,np.broadcast_to(I,y.shape)],axis=1)@inv(M[2:,:2]@y+M[2:,2:])
    U=E.swapaxes(-1,-2)@H[:,None]@E
    return U[:,:,*IDX].reshape(10,-1).T


def retract(M,h):
    omega=-J@np.einsum('a,aij->ij',h,H)
    return M@solve(np.eye(4)-omega*.5,np.eye(4)+omega*.5)


def refine(M,y,w,limit=18):
    M=reciprocal_projection(M)
    res=lambda U:(wave(U,y)-w)[:,*IDX].ravel()
    r=res(M);trace=[norm(r)]
    reason='limit';trials=0
    for _ in range(limit):
        D=tangent(M,y)
        d=np.linalg.lstsq(D,-r,rcond=None)[0]
        if norm(d)<1.e-12:reason='step';break
        for k in range(14):
            trials+=1
            try:
                N=retract(M,d*.5**k)
                q=res(N)
            except np.linalg.LinAlgError:continue
            if norm(q)<trace[-1]:
                M=N;r=q;trace.append(norm(q));break
        else:
            reason='no_improvement';break
        if trace[-2]-trace[-1]<1.e-11*trace[-2]:
            reason='residual';break
    return M,np.array(trace),dict(steps=len(trace)-1,trials=trials,stop=reason,design_cond=cond(tangent(M,y)))


def structural_seeds(y,w):
    d=sym(w[1:]-w[0])
    i1,i2=inv(d[:2]);g=y[1,0,0]
    p=sym(2*g*(i1-i2));t=sym(i1-p/g)
    _,V=np.linalg.eig(p@d[2]@inv(I-t@d[2]))
    for vec in (V,V[:,::-1]):
        G=inv(vec)
        L=vec*np.sqrt(-np.diag(G@p@G.T))
        for signs in (np.array([1.,1.]),np.array([1.,-1.])):
            F=L*signs
            k=-solve(t,F);q=sym(k.T@F)
            a=sym(w[0]-k@solve(q,k.T))
            c=inv(k.T)
            yield np.sqrt(2.)*np.block([[a@c,a@c@q+k],[c,c@q]])


def multi(M,y,w):
    starts=[M,*structural_seeds(y,w)]
    scores=[];selected=[]
    for init in starts:
        try:
            P,t,r=refine(init,y,w,limit=60)
            score=float(t[-1]);selected.append((P,t,r))
        except np.linalg.LinAlgError:
            score=np.inf;selected.append(None)
        scores.append(score)
    low=min(scores)
    choice=next(i for i,v in enumerate(scores) if v<=low+1.e-13)
    P,t,r=selected[choice]
    r.update(seed_id=choice,failed_seeds=sum(not np.isfinite(v) for v in scores),
             **{f'seed{j}_cost':v for j,v in enumerate(scores)})
    return P,t,r


def serial(U,z):return solve(I+z*U,U)


def extract(M,w,za,zb,ep,eq):
    x0=decode(M,w[0]);x1=decode(M,w[-1])
    h=sym(x0-x1);r=zb-za
    lam,V=np.linalg.eig(h)
    square=np.sqrt((lam*.5)**2+lam/r)
    labels=np.array([(1,1),(1,-1),(-1,1),(-1,-1)])
    us=[];margins=[];cost=[]
    for signs in labels:
        a=sym((V*(lam*.5+signs*square))@inv(V))
        u=sym(serial(a,-za))
        us.append(u)
        margins.append(np.linalg.eigvalsh((u+u.conj().T)*.5)[0])
        cost.append(norm(serial(u,za)-serial(u,zb)-h)/max(norm(h),1e-30))
    costs=np.asarray(cost);margins=np.asarray(margins);us=np.stack(us)
    admissible=(costs<1.e-8)&(margins>=-1.e-10)
    candidates=np.flatnonzero(admissible)
    selected=int(candidates[0]) if len(candidates) else int(np.argmax(margins))
    u=us[selected]
    pred_p=wave(M,x0+ep)
    pred_q=wave(M,x0+serial(u+eq,za)-serial(u,za))
    S=solve(I+u,I-u)
    data=dict(U=u,S=S,M=M,h=h,roots=us,margins=margins,root_costs=costs,
              hold_p=pred_p,hold_q=pred_q)
    record=dict(passive_count=len(candidates),root=selected,passive_margin=margins[selected],
                root_residual=costs[selected],eigen_cond=cond(V),spectral_sep=abs(lam[0]-lam[1]),
                sigma_bare=svd(S,compute_uv=False)[0],inverse_cond=max(cond(M[:2,:2]-z@M[2:,:2]) for z in w),
                root_status='unique' if len(candidates)==1 else ('multiple' if len(candidates) else 'nonpassive'))
    return data,record


def estimate(d,view,method):
    tic=perf_counter();cpu=process_time()
    y=d['loads'];w=d[view]
    M,singular=full_seed(y,w[:5])
    if method=='sp':M,trace,meta=refine(M,y,w[:5])
    elif method=='multi':M,trace,meta=multi(M,y,w[:5])
    else:trace=np.empty(0);meta=dict(steps=0,trials=0,stop='closed_form',design_cond='')
    fit=wave(M,y)
    meta.update(gap=singular[-2]/singular[0],sv_ratio=singular[-1]/singular[-2],
          fit_pct=100*norm(fit-w[:5])/norm(w[:5]),chart_cond=cond(M),
          defect=norm(M.T@J@M+2*J)/(2*norm(J)) if method!='svd' else '')
    values,rec=extract(M,w,d['za'],d['zb'],d['extra_p'],d['extra_q'])
    values.update(trace=trace,singular=singular,fit=fit)
    assert all(np.isfinite(x).all() for x in values.values())
    meta.update(rec);meta.update(elapsed_s=perf_counter()-tic,cpu_s=process_time()-cpu)
    return values,meta


def run(grids=PRIMARY,freqs=FREQ):
    END.mkdir(exist_ok=True,parents=True)
    for grid in grids:
        for f in freqs:
            for variant in CONFIG:
                name=case(grid,f,variant)
                d=load(LEGAL/(name+'.npz'))
                rows=[];storage={}
                for view in ('clean','noisy'):
                    for method in ('svd','sp','multi'):
                        vals,metrics=estimate(d,view,method)
                        prefix=f'{view}_{method}_'
                        storage.update({prefix+k:v for k,v in vals.items()})
                        rows.append(dict(observation_id=name+'__'+view,grid=grid,frequency_ghz=f,layout=variant,
                                         view=view,method=method,prefix=prefix,**metrics))
                save(END/(name+'.npz'),**storage)
                save_csv(END/(name+'.csv'),rows)
        print('sealed',grid,len(freqs)*len(CONFIG)*6,'endpoints')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--grid',nargs='+',choices=tuple(GRIDS),default=PRIMARY)
    p.add_argument('--frequency',nargs='+',type=float,default=FREQ)
    a=p.parse_args();run(a.grid,a.frequency)
