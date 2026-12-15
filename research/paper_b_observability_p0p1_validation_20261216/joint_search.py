"""Additional joint dual search for the three lowest-order FEM results.
Every component is itself a valid bound. A common convex average across
frequencies and codes remains valid before taking maxima.
"""
from certificates import *
def optimize(level,goal,nit,again=False):
    suffix='_long' if again else ''
    out=STORE/f'{level}{suffix}_joint_extra.json'
    if out.exists():return read(out)
    st=d.clock()
    with profiles(level,'sphere') as (F,ops):
        bank=[]
        for f,(M,inp) in ops.items():
            flag=np.any(M!=0,axis=(0,1))
            if level.startswith('L') and len(level)==2:
                assert not flag[78:126].reshape(-1,4)[:,2:].any()
            bank.append((flag,np.ascontiguousarray(M.reshape(-1,198)[:,flag]).reshape(len(M),10,-1)))
        val=np.zeros((4,len(h.CODES)));kavg=den=0.
        rows=[];xs=[];us=[];best=np.inf;primal=-1.
        for it in range(nit):
            w,e=la.eigh(F[512:,512:]);keep=w>w.max()*1.e-11
            X=-(e[:,keep]/w[keep])@(e[:,keep].T@F[512:,:512])
            P=np.vstack([np.eye(512),X])
            info=P.T@F@P
            l,u=la.eigh((info+info.T)*.5)
            primal=max(primal,np.minimum(l,1.).sum())
            U=u[:,l>=1.]
            xs.append(X);us.append(U)
            scores=np.zeros_like(val)
            extend=np.zeros_like(F)
            for j,((flag,M),(big,inp)) in enumerate(zip(bank,ops.values())):
                W=np.vstack([inp['W'],X])[flag]
                scores[j]=score(W,M,U)
                rr=big[scores[j].argmax()]
                q=np.column_stack([rr[:,:78]@inp['W'],rr[:,78:]])
                extend+=h.K*(q.conj().T@q).real
            inc=it+1.
            val+=inc*scores;kavg+=inc*U.shape[1];den+=inc
            beta=(kavg+h.K*val.max(1).sum())/den
            assert beta>primal-1e-4
            rows.append([it,primal,beta,kavg/den])
            if beta<best:
                best=beta;stop=it;arg=val.argmax(1);mx=val.max(1)/den;tr=kavg/den
            if it%4==0:print(level,rows[-1],d.runtime(st),flush=True)
            if best<goal-1e-5 or primal>=goal+1e-5:break
            F+=(extend-F)/(it+6.)
        check=0.
        for i,(M,inp) in enumerate(ops.values()):
            b=M[arg[i]]
            y=0
            for j,(X,U) in enumerate(zip(xs[:stop+1],us[:stop+1])):
                A=b[:,:78]@inp['W']+b[:,78:]@X
                y+=(j+1.)*la.norm(A-A@U@U.T)**2
            check=max(check,abs(y/((stop+1)*(stop+2)/2)-mx[i]))
        assert check<1e-6
        safe(jb.out/f'dual_path{suffix}.npz',xs=xs[:stop+1],ranks=[u.shape[1] for u in us[:stop+1]],
             vectors=np.hstack(us[:stop+1]),path=rows,primal=primal)
        result=dict(solver=level,background='sphere',assembly='removed',method='joint mixture long' if again else 'joint mixture',states=26244,
                    trace=tr,prior=0.,bound=best,cap=int(np.floor(best+1.e-6)),check=check,
                    **{'max_'+str(i):v for i,v in enumerate(mx,1)},**{'arg_'+str(i):int(v) for i,v in enumerate(arg,1)},**d.runtime(st))
        d.dump(out,result)
        print('FINAL',result,flush=True)
        return result
if __name__=='__main__':
    for level in sys.argv[1:]:optimize(level,{'L3':26,'L2':34,'L1':37}[level],64)
