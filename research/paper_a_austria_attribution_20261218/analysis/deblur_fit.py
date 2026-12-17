"""No labels, geometry or reserve data. Freeze all candidates before scoring."""
import os,sys,time,csv,json
from pathlib import Path
os.environ.update(TONE_BASE='t4',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
HERE=Path(__file__).resolve().parent
ST=HERE.parents[1]/'.artifacts'/HERE.name
DEST=ST/'deblur'; DEST.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(HERE.parent/'paper_a_vpd_tone_convergence_20261217'))
from wavelet import *
from scipy.ndimage import gaussian_filter
from scipy.special import expit,logit
from scipy.optimize import minimize
from scipy.linalg import cholesky,solve_triangular
tick=time.perf_counter
cpu=time.process_time
N=8000
def table(tag,rows):
    with (HERE/'data'/('deblur_'+tag+'.csv')).open('w',newline='') as file:
        z=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        z.writeheader();z.writerows(rows)
def prep(x):
    s=gaussian_filter(x.reshape((20,)*3),.6)
    p=(2*s-gaussian_filter(s,1.25)).ravel()
    b,c=np.quantile(x,[.5,.999])
    assert b<c<=12 and 0<x.mean()<c
    z=2*logit(np.clip((p-b)/(c-b),1.e-6,1.-1.e-6))
    l,h=-90.,90.
    for _ in range(80):
        d=.5*(l+h);v=c*expit(z+d)
        if v.sum()>x.sum():h=d
        else:l=d
    assert abs(v.sum()-x.sum())<1.e-8
    s=norm(v-x)/N**.5
    return x+(v-x)*min(1.,.30/s),dict(background=b,upper=c,offset=d,full_rms=s)
def prox(A,y,x,target,mu):
    t0=tick()
    K=A@A.T;K.flat[::len(K)+1]+=mu;L=cholesky(K/mu,lower=True,check_finite=False)
    solve=lambda q,mode:solve_triangular(L,q,lower=True,trans=mode,check_finite=False)
    def fun(q,details=False):
        z=solve(q,1);u=np.clip(target-(A.T@z)/mu,0.,12.)
        residual=y+A@(u-x);f=.5*(z@z)-z@residual-.5*mu*((u-target)@(u-target))
        if details:
            primal=.5*(residual@residual+mu*norm(u-target)**2)
            gap=.5*norm(z-residual)**2
            assert abs(primal+f-gap)<1.e-9
            return u,dict(pred_norm=norm(residual),dual_gap=gap,gap_ratio=gap/primal)
        return f,solve(z-residual,0)
    sol=minimize(fun,np.zeros(len(y)),jac=True,method='L-BFGS-B',
                 options=dict(maxiter=200,ftol=1.e-15,gtol=1.e-11,maxcor=20))
    u,r=fun(sol.x,True)
    return u,dict(**r,qp_s=tick()-t0,nit=sol.nit,nfev=sol.nfev,solver_stop=sol.message)
@t.no_grad()
def forward(systems,f,x,jacobian):
    st0=tick();M=[];T=[];err=[]
    for sy,alpha in zip(systems,fld.loss(f)):
        st=field(sy,rt(x),limit=12)
        if jacobian:M.append(jac(st.W[0].cpu().numpy(),alpha))
        T.append(st.all_T[0].cpu().numpy());err.append(float(st.err))
    assert max(err)<1.e-7
    return np.asarray(T),np.array(M),max(err),tick()-st0
def train():
    assert (HERE/'DEBLUR_DESIGN_ZH.md').exists() and not (DEST/'seal.json').exists()
    start=tick();cp0=cpu()
    f=training(2)[1];systems=[PEC(20,300.,np.array([v])) for v in f]
    build=tick()-start
    print('systems built',build,flush=True)
    stats=[];plans=[];sources=[]
    for a in [2,0]:
        st=tick()
        key,= [r for r in read('long_choices') if int(r['a'])==a and r['which']=='last' and r['method']=='Joint']
        init=load(W/'sealed'/(key['point']+'.npz'));obj=load(ST/'cross'/f'joint_{a}.npz')
        O,fr=training(a)
        assert np.array_equal(f,fr) and np.array_equal(obj['x'],init['x'])
        den,P0,nu,E,weak=powers(O,init['blank'])
        w=obj['w'];A0=obj['A'];y0=obj['y'].ravel();x0=obj['x'].ravel()
        assert np.array_equal(w,1./(6*E))
        def packy(T):return (pack(T[:,:16]-O)*np.sqrt(w[:,None])).ravel()
        assert np.array_equal(packy(init['T']),y0)
        def measures(T):
            e=T[:,:16]-O
            r2=ps(sym(e));strong=np.sqrt(np.mean(ps(e)[:3]/ps(O-init['blank'][:,:16])[:3]))
            low=np.sqrt(np.mean(ps(e)[weak]/ps(O-init['blank'][:,:16])[weak]))
            phi=np.mean(r2/E)+np.sqrt(np.mean((np.maximum(r2-nu,0)/E)**2)+1.e-12)
            return dict(raw=norm(e)/den,phi=phi,weighted=norm(packy(T)),strong=strong,weak=low)
        base=measures(init['T'])
        assert abs(float(key['raw_all'])-base['raw'])<1.e-9
        ti=tick();target,desc=prep(x0);step=target-x0
        mu=min(.003*norm(A0)**2/N,.1*norm(y0)**2/norm(step)**2)
        sources.append(dict(a=a,point=key['point'],**desc,proposal_rms=norm(step)/N**.5,mu=mu,
                     mu_trace=mu*N/norm(A0)**2,load_and_prep=tick()-st,source_s=float(key['cost_s']),
                     deriv_s=json.loads(str(obj['cost']))['time']))
        for arm,m in [('Joint',0),('Direct',1),('Protected',3),('Refit',3)]:
            A,y,x=A0,y0,x0;tarm=tick()
            for i in range(1,m+1) if m else [0]:
                info={};ttrial=tick()
                if arm=='Joint':
                    tx=x0;T=init['T'];err=0.;fs=0.
                else:
                    if arm=='Direct':tx=target
                    else:tx,info=prox(A,y,x,target if arm=='Protected' else x0,mu)
                    T,M,err,fs=forward(systems,f,tx,i<m)
                    print('field',a,arm,i,round(fs,3),flush=True)
                score=measures(T)
                delta=tx-x0
                assert np.isfinite(tx).all() and tx.max()<=12. and tx.min()>=0.
                pred=y+A@(tx-x)
                errlin=norm(packy(T)-pred)
                name=f'{a}_{arm}_{i}';out=DEST/(name+'.npz')
                np.savez(out,x=tx,T=T,blank=init['blank'],field_error=err)
                ok=(score['raw']<=base['raw'] and score['phi']<=base['phi'])
                rec=dict(a=a,arm=arm,step=i,name=name,endpoint=int(i==m),**score,rms=norm(delta)/N**.5,
                    mass_ratio=tx.sum()/x0.sum(),parallel=(delta@step)/(step@step),
                    orthogonal=norm(delta-step*(delta@step)/(step@step))/norm(step),
                    polar_cost=norm(A0@delta),nonlinear=errlin,pred=norm(pred),finite_step=norm(tx-x)/N**.5,
                    proposal_l2=norm(tx-target),field_s=fs,field_error=err if i else '',
                    trial_s=tick()-ttrial,arm_s=tick()-tarm,eligible=int(ok),**info)
                stats.append(rec)
                print(name,'raw,phi,eligible',round(score['raw'],7),round(score['phi'],7),ok,
                       'gap',info.get('gap_ratio'),'time',round(tick()-start,2),flush=True)
                if i==m:
                    plans.append(dict(a=a,arm=arm,proposal=name,accepted=int(ok),selected=name if ok else f'{a}_Joint_0'))
                if i<m:A=(M*np.sqrt(w)[:,None,None]).reshape(-1,N);y=packy(T);x=tx
    table('inputs',sources);table('train',stats);table('choices',plans)
    assert len(plans)==8 and len(stats)==16
    lock=dict(inputs=sources,training=stats,choices=plans,train_wall=tick()-start,train_cpu=cpu()-cp0,setup=build)
    (DEST/'choice.json').write_text(json.dumps(lock))
    print('training frozen',lock['train_wall'],flush=True)
    del systems
    t0=tick();f7=fld.fc*1.318;one=PEC(20,300.,np.array([f7]))
    b7=one.D[0,:,:16].cpu().numpy();build7=tick()-t0
    reserve=[]
    for r in stats:
        name=r['name'];x=load(DEST/(name+'.npz'))['x']
        t7,_,err,dt=forward([one],np.array([f7]),x,False)
        np.savez(DEST/(name+'_h2.npz'),x=x,T=t7[0],blank=b7,err=err,f=f7)
        reserve.append(dict(name=name,err=err,wall_s=dt))
        print('seventh',name,round(dt,3),flush=True)
    table('prediction',reserve)
    cost=dict(train_s=lock['train_wall'],build_s=build,train_cpu=lock['train_cpu'],h2_s=tick()-t0,h2_build=build7,
              total_s=tick()-start,cpu_s=cpu()-cp0)
    table('cost',[cost]);lock.update(reserve=reserve,cost=cost)
    (DEST/'seal.json').write_text(json.dumps(lock))
    print('sealed',cost,flush=True)
if __name__=='__main__': train()
