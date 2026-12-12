"""RF-only online pass. This executable opens no generated or parent truth."""
from common_rf import *
from intrinsic import sym,Chart,lft,gn,J,chart_matrix
from parent_array import joint_diag_eigenvectors,reciprocal_frame_multi_diag,general_graph_sign_sync
from bm import solve_bm,dual_upper,grounded_certificate
from numpy.linalg import inv,solve,norm,cond
from time import perf_counter,process_time
import argparse


def exact_ring2(C):
    """Dynamic program on a cyclic graph with edges of length 1 or 2."""
    n=len(C);i,j=np.nonzero(C)
    if n<5 or np.any(np.minimum(abs(i-j),n-abs(i-j))>2):
        raise ValueError('requires n>=5 and edges at most two cyclic steps apart')
    # Anchor 0 = +1. Keep a deterministic representative in ties.
    best=(-np.inf,None)
    for s1 in (1,-1):
        states={(1,s1):(C[0,1]*s1,(1,s1))}
        for k in range(2,n):
            new={}
            for (a,b),(v,path) in states.items():
                for x in (1,-1):
                    score=v+x*(a*C[k-2,k]+b*C[k-1,k])
                    if (b,x) not in new or score>new[b,x][0]:
                        new[b,x]=(score,path+(x,))
            states=new
        for (a,b),(v,path) in states.items():
            v+=b*C[0,n-1]+a*C[0,n-2]+s1*b*C[1,n-1]
            if v>best[0]:best=v,path
    return np.array(best[1],float)


def recover_columns(y,w):
    n=len(y[0]);eye=np.eye(n);b=sym(w[1:]-w[0])
    g1,g2=np.trace(y[1:3],axis1=-1,axis2=-2)/n
    i1,i2=inv(b[:2])
    p=sym((i1-i2)/(1/g1-1/g2));t=sym(i1-p/g1)
    B=[p@d@inv(eye-t@d) for d in b[2:-1]]
    V=joint_diag_eigenvectors(B,list(y[3:-1]),n_refine=3)
    G=inv(V);L=V*np.sqrt(-np.diag(G@p@G.T))
    obs=sym(-L.T@b[-1]@inv(eye-t@b[-1])@L)
    C=(obs*y[-1].conj()).real
    C[abs(y[-1])<1e-10]=0.;np.fill_diagonal(C,0)
    return sym(C),L,t,obs


def seed_chart(L,t,s,w0):
    F=L*s
    k=-solve(t,F);q=sym(k.T@F)
    return Chart(sym(w0-k@solve(q,k.T)),k,q)


def predict(M,w,y,target,loads):
    g=inv(M)
    before=lft(g,w[0]);after=lft(g,target)
    u=sym(after)-sym(before)
    h=lft(M,sym(after)+loads)
    return u,h,after-before,lft(M,after+loads)


def fit_arm(y,w,target,loads,L,t,s):
    start=perf_counter()
    seed=seed_chart(L,t,s,w[0])
    M,report,trace=gn(y,w,seed,mode='sp',outer_limit=3,inner_limit=15)
    u,h,_,_=predict(M,w,y,target,loads)
    report['solve_s']=perf_counter()-start
    return dict(M=M,u=u,h=h,trace=trace),report


def checks(M,y,w):
    j=J(len(w[0]))
    return dict(frame_cond=cond(M),defect=norm(M.T@j@M+2*j)/(2*norm(j)),
            fit=norm((lft(M,y)-w)[:,*np.triu_indices(len(w[0]))]))


def snapshot(result,arr,row,prefix,omit=()):
    for key,x in result.items():
        if key in omit:continue
        if np.ndim(x)>0:arr[prefix+key]=x
        else:row[prefix+key]=x


def fit(y,w,target,loads,seed=7209):
    tic=perf_counter();cpu=process_time()
    row={};arr={}
    t0=perf_counter()
    native,_=reciprocal_frame_multi_diag(y[:3],y[3:-1],y[-1],w[:3],w[3:-1],w[-1])
    u,h,ur,hr=predict(native,w,y,target,loads)
    row['native_s']=perf_counter()-t0
    arr.update(native_u=u,native_h=h,raw_u=ur,raw_h=hr)
    t0=perf_counter()
    C,L,t,obs=recover_columns(y,w)
    row['column_s']=perf_counter()-t0
    arr.update(C=C,L=L)
    t0=perf_counter()
    old,_=general_graph_sign_sync(obs,y[-1])
    row.update(old_sign_s=perf_counter()-t0,old_sign_obj=old@(C@old))
    arr['s_old']=old
    # Both sphere optimizations and the online choice precede the exact DP.
    t0=perf_counter()
    two=solve_bm(C,rank=2,seed=seed,start='random')
    four=solve_bm(C,rank=4,seed=seed+1,start='spectral')
    chose=two if two['rounded']>four['rounded']+1.e-12*np.sum(abs(C)) else four
    sb=chose['s']
    cert=grounded_certificate(C,sb)
    rb_upper=dual_upper(C,sb[:,None])
    row.update(bm_sign_s=perf_counter()-t0,chosen_rank=2 if chose is two else 4,
        bm_obj=chose['rounded'],bm_upper=min(two['upper'],four['upper'],rb_upper['upper']))
    arr['s_bm']=sb
    snapshot(two,arr,row,'r2_',('dual',));snapshot(four,arr,row,'r4_',('dual',))
    snapshot(cert,arr,row,'bm_');snapshot(rb_upper,arr,row,'round_',('dual',))
    t0=perf_counter();se=exact_ring2(C)
    raw_s=perf_counter()-t0
    ce=grounded_certificate(C,se);dpe=dual_upper(C,se[:,None])
    row.update(dp_raw_s=raw_s,dp_sign_s=perf_counter()-t0,dp_obj=se@(C@se))
    arr['s_dp']=se
    snapshot(ce,arr,row,'dp_');snapshot(dpe,arr,row,'exact_',('dual',))
    total=np.sum(abs(C));row.update(weight=total,shared=int(np.array_equal(se,sb)))
    assert row['dp_obj']>=max(row['bm_obj'],row['old_sign_obj'])-1e-10*max(total,1)
    # P3 and BM with identical signs produce one identical trajectory.
    bm,bm_diag=fit_arm(y,w,target,loads,L,t,sb)
    if row['shared']:dp,dp_diag=bm,bm_diag
    else:dp,dp_diag=fit_arm(y,w,target,loads,L,t,se)
    row.update(bm_total_s=row['column_s']+row['bm_sign_s']+bm_diag['solve_s'],
               dp_total_s=row['column_s']+row['dp_sign_s']+dp_diag['solve_s'])
    snapshot(bm,arr,row,'bm_')
    if not row['shared']:snapshot(dp,arr,row,'dp_')
    snapshot(bm_diag,arr,row,'bm_');snapshot(dp_diag,arr,row,'dp_')
    for name,M in [('native',native),('bm',bm['M']),('dp',dp['M'])]:
        snapshot(checks(M,y,w),arr,row,name+'_')
    assert all(np.isfinite(x).all() for x in arr.values())
    row.update(actual_s=perf_counter()-tic,cpu_s=process_time()-cpu)
    return row,arr


def run(resume=False):
    PRED.mkdir(parents=True,exist_ok=True)
    for obs,dut,f in records():
        out=PRED/(obs+'.npz')
        if resume and out.exists() and out.with_suffix('.csv').exists():continue
        with np.load(LEGAL/(obs+'.npz')) as z: data=dict(z)
        rows=[];arrays={}
        for idx,(graph,m,y,w,target,loads) in enumerate(conditions(data)):
            # Same random starts for the paired graph interventions.
            r,a=fit(y,w,target,loads,seed=7209+2*dut)
            rows.append(dict(observation_id=view(obs,graph,m),parent=obs,dut=dut,frequency_ghz=f,
                      graph=graph,mult=m,idx=idx,**r))
            arrays.update({str(idx)+'_'+k:v for k,v in a.items()})
        np.savez_compressed(out,**arrays)
        write(out.with_suffix('.csv'),rows)
        print(obs,len(rows),round(sum(x['actual_s'] for x in rows),3),'s',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true')
    run(p.parse_args().resume)
