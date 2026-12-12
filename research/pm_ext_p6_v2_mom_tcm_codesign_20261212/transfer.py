"""Post-seal path Jacobians. No estimation or candidate selection here."""
from score import *
TAG='n5_r1_l150_main'
def calc(c,ms,x):
    a=[];j=[]
    for f,m in zip(c['fs'],ms):
        z,e=material(m,x)
        if f==3.:
            s,J,h,H=deriv(z,e,m[-1],loads(c,f),f)
        else:
            w,i=drive(z,loads(c,f))
            s,J=upper(w),jac(e,i,m[-1])
        a.append(s);j.append(J)
    z,e=material(ms[-1],x)
    s,i=matched(z,oob)
    return real(np.concatenate(a)),real(np.vstack(j)),[(real(h),real(H)),(real(s[W]),real(jac(e,i[None],ms[-1][-1])))]
def calc_one(c,arm,mats,object_id,x0,x1,obs,sol,gt,ot,readouts,nodes=10):
    i=object_id;j=c['fs'].index(3.)
    q=c['fs']
    x=x1-x0
    a0,_,h0=calc(c,mats,x0)
    a1=real(sol['s'][i].ravel()); a=real(gt['target'][i].ravel());sigma=SIG*np.sqrt(len(q))
    n=real(obs['y'][i].ravel())-a
    values,weights=np.polynomial.legendre.leggauss(nodes)
    A=0;H=[0,0]
    for v,w in zip(values,weights):
        _,J,h=calc(c,mats,x0+(.5+.5*v)*x)
        A=A+J*(w/2)
        for k in range(2):H[k]=H[k]+h[k][1]*(w/2)
    errA=rel(A@x,a1-a0)
    U0,s,Vh=la.svd(A/sigma,full_matrices=False,check_finite=False)
    r=int((s*.1*np.sqrt(x.size)>=1).sum())
    V=Vh[:r].T;bad=Vh[r:].T
    inv=(V/s[:r])@U0[:,:r].T/sigma
    result=[]
    wave=[]
    for k,(which,target,blank,pred) in enumerate([
            ('H3',gt['h'][i,j],gt['h0'][j],sol['h'][i,j]),('out',ot['s'][i],ot['s0'],readouts['out'][i])]):
        y=real(target);scale=la.norm(target-blank)
        N=H[k];base=h0[k][0]
        e=real(pred)-y
        T=N@inv
        raw=base-y
        gg=raw-T@(a0-a)
        t=T@(a1-a)
        noise=T@n
        residual=T@(a1-a-n)
        weak=(N@bad)@(bad.T@x)
        terms=np.array([gg,t,weak])
        err=rel(terms.sum(0),e)
        if max(err,errA)>5.e-7:
            if nodes<40:return calc_one(c,arm,mats,object_id,x0,x1,obs,sol,gt,ot,readouts,nodes*2)
            raise ValueError((arm,i,err,errA))
        hs=la.norm(N)
        result.append(dict(arm=arm,id=i+1,observable=which,rank=r,nodes=nodes,verifyA=errA,verifyH=err,
            Hnorm=hs,weakH=la.norm(N@bad)/hs,transfer=sigma*la.norm(T)/scale,weak_scale=.1*la.norm(N@bad)/scale,
            actual=la.norm(e)/scale,raw=la.norm(raw)/scale,grid=la.norm(gg)/scale,active=la.norm(t)/scale,
            noise=la.norm(noise)/scale,fit=la.norm(residual)/scale,weak=la.norm(weak)/scale,
            grid_share=gg@e/(e@e),active_share=t@e/(e@e),weak_share=weak@e/(e@e)))
        wave.append(np.vstack([e,gg,t,weak,noise,residual,raw])/scale)
    return result,wave
def run_transfer():
    start=clock()
    xs=[resample(v,5).ravel() for v in inputs(12)]
    records=[];signals={};cost=[]
    for arm in ('baseline','original','mobile','combined'):
        t=clock();c=read('E')[arm]
        m=load(c,5,c['fs']+[oob])
        d=ident('E',arm,6)
        obs,sol,gt,ot,rd=[dict(np.load(d/(file+'.npz'))) for file in ['legal',TAG,'offline','oob',TAG+'_reads']]
        for k in range(6):
            result,w=calc_one(c,arm,m,k,xs[k],sol['x'][k],obs,sol,gt,ot,rd)
            records.extend(result)
            for h in range(2):signals[f'{arm}_{k+1}_{h}']=w[h]
        print(arm,runtime(t),flush=True)
        cost.append(dict(arm=arm,**runtime(t)))
    table(DATA/'transfer.csv',records)
    table(DATA/'transfer_cost.csv',cost)
    np.savez_compressed(DATA/'transfer.npz',**signals)
    print('done',runtime(start))
if __name__=='__main__':run_transfer()
