"""Five standards on column spaces, including poles. No material or test observation is accessed."""
import csv,json,time
from pathlib import Path
import numpy as np
from numpy.linalg import svd,norm,solve
root=Path(__file__).resolve().parent/'evidence'
def orth(z):return np.linalg.qr(z,mode='reduced')[0]
def right(a,b):return solve(b.T,a.T).T
def design(q,r):
    c=np.linalg.qr(r,mode='complete')[0][:,r.shape[1]:]
    return np.kron(orth(q).T,c.conj().T)
def recover(ub,standards,pairs,target,eps=0.):
    n=len(ub);eye=np.eye(n)
    op=np.vstack([design(np.vstack((y,eye)),p) for y,p in zip(standards,pairs)])
    _,s,h=svd(op,full_matrices=False)
    if s[-2]<=1.e-13:raise ValueError('five standards do not identify the upstream map')
    network=h[-1].conj().reshape(2*n,2*n,order='F')
    d=solve(network,orth(target))
    num=np.hstack((-eye,eye-ub));den=np.hstack((eye,eye+ub))
    result=right(num@d,den@d)
    dn=np.sqrt(2.*len(standards))*eps/s[-2]
    cond=norm(np.linalg.inv(network),2)
    if cond*dn<1 and eps<1:
        x=cond/(1.-dn*cond)*(eps+dn*norm(d,2))
        margin=svd(den@d,compute_uv=False)[-1]-norm(den,2)*x
        bound=norm(num-result@den,2)*x/margin if margin>0 else np.inf
    else:bound=np.inf
    return result,dict(gap=s[-2],smallest=s[-1],bound=bound,delta_N=dn,
        estimated_condition=np.linalg.cond(network),denom=svd(den@d,compute_uv=False)[-1])
def run():
    tick=time.perf_counter();cpu=time.process_time()
    rng=np.random.default_rng(261212507)
    n=4;I=np.eye(n);O=0.*I
    def mix(n):
        return orth(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))
    def perturbed(z,e):
        q=np.linalg.qr(z,mode='complete')[0]
        return q[:,:n]*np.sqrt(1.-e**2)+q[:,n:]@mix(n)*e
    graph=lambda y:np.vstack((y,I))
    L=2*I-np.roll(I,1,1)-np.roll(I,-1,1)
    std=[O,I,2*I,np.diag([.25,.75,1.5,2.5]),.5*(I+L)]
    ub=.8*I
    off=np.zeros_like(I);off[0,1]=off[1,0]=1
    target=(.35+.04j)*I+(.12+.02j)*off
    flip=np.diag([-1,1,1,1])
    alt=flip@target@flip
    wave=lambda y:right(I-y,I+y)
    st=wave(ub+target)
    delta=[norm(flip@a@flip-a,2)*.25 for a in std]
    assert delta[:4]==[0.]*4 and delta[4]>0
    facts=dict(first_four=delta[:4],connected=delta[4],target_reading=norm(.25*(flip@alt@flip-target)),
          true_wave_difference=norm(wave(ub+alt)-st,2),min_target_H=svd((ub+target).real,compute_uv=False)[-1])
    out=[]
    tests=[('standard_'+str(i),np.block([[O,I],[I,-a]]),st) for i,a in enumerate(std)]
    tests+=[('target',np.block([[O,I],[I,-target]]),st),('reference_cayley',np.eye(8),-I)]
    tests+=[('coupled_'+str(j),mix(8)@np.diag(np.geomspace(1,c,8))@mix(8),st) for j,c in enumerate((1,10,100,1.e4))]
    for label,net,s in tests:
        gt=np.vstack((I-s-ub@(I+s),I+s))
        bases=[graph(y) for y in std]+[gt]
        obs=[net@z@mix(n) for z in bases]
        poles=[int(norm(p[n:],2)<1.e-12*norm(p,2)) for p in obs]
        if label.startswith('standard') or label=='target' or label=='reference_cayley':assert sum(poles)>=1
        A=np.vstack([design(g,p) for g,p in zip(bases[:5],obs[:5])])
        rank4=np.linalg.matrix_rank(A[:64],tol=1.e-11)
        rank5=np.linalg.matrix_rank(A,tol=1.e-11)
        assert rank4==60 and rank5==63
        for e in [0.,1.e-7]:
            meas=obs if e==0 else [perturbed(p,e)@mix(n) for p in obs]
            errs=[]
            for p,q in zip(obs,meas):
                a,b=orth(p),orth(q)
                errs.append(norm(a@a.conj().T-b@b.conj().T,2))
            hat,info=recover(ub,std,meas[:5],meas[-1],eps=e*1.001)
            if not np.isfinite(info['bound']):info['bound']='unresolved'
            err=norm(hat-s,2)
            if e>0 and info['bound']!='unresolved':assert err<=info['bound']
            out.append(dict(case=label,eps=e,n_poles=sum(poles),index=' '.join(str(i) for i,g in enumerate(poles) if g),
                rank4=int(rank4),rank5=int(rank5),kappa=np.linalg.cond(net),max_input_error=max(errs),error=err,**info))
    with (root/'frames.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
    gate=dict(ambiguity=facts,rows=len(out),wall_s=time.perf_counter()-tick,cpu_s=time.process_time()-cpu)
    path=root/'frame_example.json'
    if not path.is_file():path.write_text(json.dumps(gate,indent=2)+'\n')
    print(gate)
if __name__=='__main__':run()
