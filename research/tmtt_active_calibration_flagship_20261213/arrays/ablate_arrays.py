"""Post-freeze additive-coordinate control. Reads only legal inputs and frozen BM signs."""
from array_paths import *
from array_engine import recover_columns,seed_chart,predict
from _tmtt_intrinsic import Tangent,chart_matrix,update
from scipy.sparse.linalg import LinearOperator,lsmr
from numpy.linalg import inv,norm
from time import perf_counter,process_time


def additive(y,w,base):
    n=len(y[0])
    v=np.triu_indices(n)
    def residual(point):
        b=point.a+point.k@inv(point.q+y)@point.k.T
        return (b-w)[:,*v].ravel()
    p=base;r=residual(p);trace=[norm(r)]
    stop='cap';iters=tests=0
    for _ in range(3):
        jac=Tangent(p,y,'eu')
        op=LinearOperator(jac.shape,jac.matvec,jac.rmatvec,dtype=complex)
        ans=lsmr(op,-r,maxiter=15,atol=1e-8,btol=1e-8)
        h=ans[0];iters+=ans[2]
        if norm(h)<1e-11:
            stop='step';break
        H=jac.unpack(h)
        for j in range(10):
            tests+=1
            q=update(p,H*.5**j,'eu')
            try:r1=residual(q)
            except np.linalg.LinAlgError:continue
            cost=norm(r1)
            if np.isfinite(cost) and cost<trace[-1]:
                p=q;r=r1;trace.append(cost);break
        else:
            stop='no_decrease';break
        if trace[-2]-trace[-1]<1e-10*trace[-2]:
            stop='cost';break
    return p,np.asarray(trace),dict(stop=stop,steps=len(trace)-1,lsmr_iters=iters,condition=ans[6],trials=tests)


def run():
    dest=RUN/'ablation'
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    tick=perf_counter();proc=process_time()
    for src in read(LEGAL/'index.csv'):
        if not src['observation_id'].endswith('__base'):continue
        g=src['group'];file=g+'.npz'
        with np.load(LEGAL/file) as z:y=z['loads'][0];w=z['waves'][0];t=z['target'][0];h=z['heldloads']
        C,L,T,_=recover_columns(y,w)
        with np.load(END/file) as z:
            assert np.allclose(z['0_bm_C'],C,atol=1e-12,rtol=1e-12)
            s=z['0_bm_signs']
            assert np.allclose(z['0_bm_L'],L,atol=1e-12,rtol=1e-12)
        beg=perf_counter();cpu=process_time()
        init=seed_chart(L,T,s,w[0])
        point,trace,info=additive(y,w,init)
        M=chart_matrix(point)
        info.update(gn_s=perf_counter()-beg,cpu_s=process_time()-cpu)
        yh,wave,_,_=predict(M,w,y,t,h)
        u0,h0,_,_=predict(chart_matrix(init),w,y,t,h)
        assert np.all(np.diff(trace)<0)
        save(dest/file,dict(a=point.a,k=point.k,q=point.q,trace=trace,delta_y=yh,held=wave,
                           initial_y=u0,initial_h=h0))
        rows.append(dict(observation_id=src['observation_id'],group=g,**info))
        if not len(rows)%75: print(len(rows),round(perf_counter()-tick,3),flush=True)
    assert len(rows)==540
    write(dest/'observations.csv',rows)
    print('done',len(rows),perf_counter()-tick,'wall',process_time()-proc,'CPU')

if __name__=='__main__':run()
