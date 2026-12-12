"""Training only. Linearized transfer from three fitting frequencies to a fourth."""
from trace_input import *
import torch
def norm(x):return torch.linalg.vector_norm(x)
def re(a,b):return float(norm(a-b)/norm(b).clamp_min(1.e-24))
def dot(a,b):return float((a*b).sum())
def recalc(L,H,D):
    # Right multiplication by (I+D^{-1}L^TL)^{-1}, avoiding a volume Gram.
    M=(L/D[None,:])@L.T
    M.diagonal().add_(1.)
    R=torch.linalg.cholesky(M)
    Y=torch.cholesky_solve(L@(H.T/D[:,None]),R)
    Q=H-Y.T@L
    return Q,R,Y
@torch.no_grad()
def build(pairs,truth,out):
    setup('cuda')
    n=24**3
    assert tuple(FIT_FREQS)==(2.4,3.,3.6,4.2)
    stamp=clock()
    with np.load('pairs.npz') as inp:sigs=inp['sig'];obs=inp['obs']
    assert obs.shape==(200,4,24,4,4)
    cols={tag:torch.empty((200,272,n),device='cuda',dtype=torch.float32) for tag in ('transfer','direct')}
    rows=[];checks=[]
    probe=tensor(np.cos(np.arange(n)*.9623+.918))
    vec=tensor(np.sin(np.arange(272)*1.47+.237))
    for i in range(200):
        tick=clock()
        x=pairs[i,0].flatten().double()
        z=x.cpu().numpy();sig=sigs[i]
        eng=Open(frontend(obs[i],'A')[0],sig,24,identity_volume)
        eng.checked=False
        st=eng.state(z)
        G,_,diag=compressed(st,eng,'cuda')
        assert G.shape==(1088,n)
        jp=G*(1+x/3.).square()[None,:]
        L,H=jp[:816],jp[816:]
        D=tensor(36.*(sig/S70)**2/np.minimum(2.,np.sqrt(.15**2+z*z)))
        Q,R,Y=recalc(L,H,D)
        # Independent action using the small dual on the right-hand side.
        k=torch.cholesky_solve((L@probe)[:,None],R).ravel()
        projected=probe-(L.T@k)/D
        check=re(Q@probe,H@projected)
        # Independent transpose action with unequal diagonal factors.
        b=H.T@vec
        c=torch.cholesky_solve((L@(b/D))[:,None],R).ravel()
        adj=b-L.T@c
        adj_err=re(Q.T@vec,adj)
        normal_error=re(k,L@projected)
        balance=abs(dot(vec,H@projected)-dot(probe,adj))/float(norm(probe)*norm(adj))
        e=(polar(pairs[i,1].flatten().double())-polar(truth[i].flatten().double()))
        a=Q@e;v=H@e
        qmag=float(norm(Q));hmag=float(norm(H))
        assert np.isfinite([qmag,hmag,check,adj_err,balance]).all() and min(qmag,hmag)>0
        assert max(check,adj_err,balance)<1.e-6 and normal_error<1.e-3
        row=dict(idx=i,pde=st.pde,rhs=eng.rhs,**diag,low_residual=normal_error,
            action_error=check,transpose_error=adj_err,duality=balance,Q_norm=qmag,H_norm=hmag,
            condition_factor_diag=float(R.diagonal().max()/R.diagonal().min()),
            alignment=dot(Q,H)/(qmag*hmag),removed=re(Q,H),direct_energy=dot(v,v),transfer_energy=dot(a,a),
            before=float(norm(L@e)),after=float(norm(L@(e-(L.T@torch.cholesky_solve((L@e)[:,None],R).ravel())/D))))
        assert row['after']<=row['before']*(1.+1.e-7)
        for tag,arr in [('direct',H),('transfer',Q)]:
            M=cols[tag][i]
            M.copy_(arr)
            row[tag+'_cast']=re(M.double(),arr)
            row[tag+'_matvec']=re((M@e.float()).double(),arr@e)
        checks.append(torch.stack([a,v,Q@probe,H@projected,vec]))
        torch.cuda.synchronize()
        row.update(elapsed_s=clock()-tick,cumulative_s=clock()-stamp)
        rows.append(row)
        if (i+1)%5==0:
            print('metric',i+1,'field',row['pde'],'err',check,'t',round(clock()-stamp,3),flush=True)
            write_csv(out/'metric.csv',rows)
        del G,jp,L,H,Q,R,Y,eng,st
    np.savez_compressed(out/'checks.npz',values=torch.stack(checks).cpu().numpy(),index=np.arange(200))
    return cols
