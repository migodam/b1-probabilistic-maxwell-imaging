"""All reconstructions and pre-score transfer forecasts. No measurement holdouts are read."""
import argparse, json, time, os
from pathlib import Path
import numpy as np
from scipy import linalg as la
from scipy.sparse.linalg import LinearOperator
from a_metric import (WORK,setup,store,Metric,real_rows,take_upper,coded,prior_cv,write_json,
                      write_npz,FREQ,corresponding_real_jac)
from contract import (TARGETS,NC,held_probe_response,MATERIAL_BOUNDS,real_jac)
from reconstruct import regularizer,fixtures,ledger_sum,original_mvp,TOLERANCE
from material_polish import polish

METHOD={'ideal':'ideal_full_array','coded':'pm_one_stage'}
ARMS=('L2','BAE','scalar')
TRIALS=6
def prefix(n,target,view):return f'n{n}_{target}_{view}'
def inputs(n,target,view):
    parent=store(n)
    _,g,_=setup(n)
    with np.load(parent/'legal'/f'{target}.npz') as r:
        y=r[f'{view}_70']
        noise=float(r[f'{view}_sigma_70'])
    # Read just the incumbent material from the corresponding legal, single-view fit.
    with np.load(parent/'predictions'/f'{target}_70_{METHOD[view]}.npz') as p:
        x=p['x'][-1].ravel()
    return x,y,g,noise
def field(x,station,view,cache=None):
    if cache is None:cache=[None]*4
    packet=[]
    for i,model in enumerate(station[:4]):
        s,ds,st,e=model.evaluate(x,jac=True,cache=cache[i])
        if not np.isfinite(e) or e>1e-5:raise ArithmeticError(f'VIE {i} defect {e}')
        packet.append((s,real_jac(ds[:16,:16]),st,e))
    return packet

def linear_data(packet,view,g,y,sigma):
    residual=[]; basis=[]
    for i,(s,J,_,_) in enumerate(packet):
        s=s[:16,:16]
        if view=='coded':
            w,H=coded(s,g[i],derivative=True)
            B=corresponding_real_jac(H)
        else:
            w,B=s,None
        residual.append(real_rows(take_upper(w-y[i]))/sigma)
        basis.append((J/sigma,B))
    return np.concatenate(residual),basis

def forecast(metric,x,basis,R):
    """Thermal L2 sensitivity to each noise source on the fixed free set, exact traces."""
    free=(x>1e-3)&(x<5.5-1e-3)
    J=np.concatenate([a[:,free] if H is None else H@a[:,free] for a,H in basis],axis=0)
    P=(R.T@R)[free]
    H=J.T@J+P[:,free].toarray()
    F=la.cho_factor(H,lower=True,check_finite=False)
    K=la.cho_solve(F,J.T,check_finite=False)
    scale=np.linalg.norm(x)
    def rel(u):return float(np.linalg.norm(u)/scale)
    bias=-la.cho_solve(F,P@x,check_finite=False)
    mean=K@metric.mu
    therm=rel(K)
    low=rel(K@metric.U.reshape(K.shape[1],-1))
    dia=np.sqrt(sum(rel(block@d)**2 for block,d in zip(np.split(K,4,axis=1),metric.shrink)))
    sw=rel(K@metric.G.reshape(K.shape[1],metric.G.shape[2]))
    return dict(directions=int(free.sum()),local_disc_mean=rel(mean),local_prior_bias=rel(bias),
        local_disc_rms=float(np.sqrt(low**2+dia**2+rel(mean)**2)),local_thermal=therm,local_switch=sw,
        local_total=float(np.sqrt(therm**2+low**2+dia**2+sw**2+rel(mean+bias)**2)),
        local_clean=float(np.hypot(therm,rel(bias))))
class Objective:
    def __init__(self,arm,station,start,metric,view,g,y,sig,R):
        self.arm=arm;self.station=station;self.M=metric
        self.view=view;self.g=g;self.y=y;self.sig=sig;self.R=R;self.Rt=R.T.tocsr()
        self.point=None;self.state=start;self.best=None;self.maxdefect=0.;self.count=0
        self.pen=len(R.indptr)-1
    def transform(self,r,t=False):
        if self.arm=='BAE':return self.M.whiten(r,t)
        if self.arm=='scalar':return r/self.M.sdev
        return r
    def eval(self,x):
        if self.point is not None and np.array_equal(x,self.point):return self.val
        if self.point is not None:self.state=field(x,self.station,self.view,[p[2] for p in self.state])
        self.count+=1
        self.maxdefect=max(self.maxdefect,max(p[3] for p in self.state))
        r,blocks=linear_data(self.state,self.view,self.g,self.y,self.sig)
        data=self.transform(r-self.M.mu if self.arm=='BAE' else r)
        res=np.r_[data,self.R@x]/np.sqrt(NC)
        # Exact linear operator of the frozen-metric residual, only the material is updated.
        def right(v):
            v=v.ravel()
            u=self.transform(np.concatenate([J@v if H is None else H@(J@v) for J,H in blocks]))
            return np.r_[u,self.R@v]/np.sqrt(NC)
        def left(u):
            z=self.transform(u.ravel()[:len(r)],True)
            v=self.Rt@u.ravel()[len(r):]
            for w,(J,H) in zip(np.split(z,4),blocks):
                v+=J.T@(w if H is None else H.T@w)
            return v/np.sqrt(NC)
        op=LinearOperator((len(res),len(x)),matvec=right,rmatvec=left,dtype=float)
        self.val=res,op;self.point=x.copy()
        # All rejected trials are charged. A separate snapshot tracks the lowest audited cost.
        cost=float(res@res)
        if self.best is None or cost<self.best[0]:
            self.best=(cost,x.copy(),np.stack([p[0] for p in self.state]),float(np.mean(r*r)**.5))
        return self.val
    def fun(self,x):return self.eval(x)[0]
    def jac(self,x):return self.eval(x)[1]

def checked(op):
    rng=np.random.default_rng(13)
    v=rng.normal(size=op.shape[1]);u=rng.normal(size=op.shape[0])
    lhs=u@op.matvec(v);rhs=v@op.rmatvec(u)
    err=abs(lhs-rhs)/max(1,abs(lhs),abs(rhs))
    assert err<1.e-8
    return err

def solve(n,target,view,device,k):
    folder=WORK/'a';name=prefix(n,target,view)
    if all((folder/f'{name}_{arm}.npz').exists() for arm in ARMS):return
    print('pilot',name,flush=True)
    t=time.perf_counter();c=time.process_time()
    station=fixtures(n,held=True,device=device);before=ledger_sum(station)
    x,y,g,sig=inputs(n,target,view)
    R=regularizer(n)
    base=field(x,station,view)
    start_w=time.perf_counter()-t;start_c=time.process_time()-c
    start_mvp=original_mvp(station,before)
    mt=time.perf_counter();mc=time.process_time()
    sc=np.stack([p[0][:16,:16] for p in base])
    M=Metric(n,view,sc,sig)
    mt=time.perf_counter()-mt;mc=time.process_time()-mc
    diag=time.perf_counter()
    checks=M.check()
    raw,basis=linear_data(base,view,g,y,sig)
    info=forecast(M,x,basis,R)
    del basis
    info.update(grid_pred=M.grid_pred.tolist(),switch_pred=M.switch_pred.tolist(),
                thermal_sigma=sig,prior_rms_scale=M.sdev,whitening_defect=checks,
                pilot_rms=float(np.sqrt(np.mean(raw**2))),metric_s=mt,shared_start_s=start_w,
                diag_s=time.perf_counter()-diag,logdet=float(M.logdet),view=view,target=target,n=n)
    write_json(folder/f'{name}_forecast.json',info)
    # Nuisance covariance factors are reproducible from the snapshots, codebook and moments.
    write_npz(folder/f'{name}_state.npz',s=sc,mu_over_sigma=M.mu,grid_variance=M.diag_grid,
              switch_variance=M.diag_switch,raw_over_sigma=raw)
    for arm in ARMS[k%3:]+ARMS[:k%3]:
        path=folder/f'{name}_{arm}.npz'
        if path.exists():continue
        wall=time.perf_counter();cpu=time.process_time()
        old=ledger_sum(station)
        obj=Objective(arm,station,base,M,view,g,y,sig,R)
        err=checked(obj.jac(x))
        accepted=[obj.best]
        def keep(z,event):
            accepted[0]=(event['objective']*2,z.copy(),np.stack([p[0] for p in obj.state]),obj.best[3])
        ans=polish(obj.fun,obj.jac,x,MATERIAL_BOUNDS,max_nfev=TRIALS,inner_maxiter=150,
                   callback=keep,data_rows=len(raw),**TOLERANCE)
        _,xc,S,_=accepted[0]
        assert np.array_equal(xc,ans.x) and ans.cost<=ans.initial_cost+1.e-10 and obj.count==ans.nfev
        assert np.isfinite(xc).all() and xc.min()>=0 and xc.max()<=5.5
        fit_s=S[:,:16,:16]
        waves=fit_s if view=='ideal' else np.stack([coded(s,g[i]) for i,s in enumerate(fit_s)])
        thermal_rms=float(np.linalg.norm(take_upper(waves-y))/(sig*np.sqrt(len(raw))))
        train_s=time.perf_counter()-wall+start_w+(mt if arm!='L2' else 0.)
        forecast_start=time.perf_counter()
        h1=np.stack([held_probe_response(s,g[i]) for i,s in enumerate(S)])
        last,_,_,eh=station[-1].evaluate(xc)
        if not np.isfinite(eh) or eh>1.e-5:raise ArithmeticError(f'prediction failed: {eh}')
        h2=coded(last[:16,:16],g[-1])
        predict_s=time.perf_counter()-forecast_start
        cost=train_s+predict_s
        cpu_s=time.process_time()-cpu+start_c+(mc if arm!='L2' else 0.)
        md=dict(n=n,target=target,view=view,arm=arm,device=device,
            nfev=int(ans.nfev),accepted=int(ans.nit),stop=ans.stop,optimality=float(ans.optimality),
            train_rms=thermal_rms,initial=float(ans.initial_cost),final=float(ans.cost),
            weighted_rms=float(np.linalg.norm(ans.fun[:len(raw)])*np.sqrt(NC/len(raw))),
            shared_start_s=start_w,metric_s=(mt if arm!='L2' else 0.),seconds=train_s,
            prediction_s=predict_s,extra_s=cost,extra_cpu_s=cpu_s,extra_mvp=int(original_mvp(station,old)+start_mvp),
            adjoint_defect=float(err),original_defect=float(max(obj.maxdefect,eh)))
        write_json(path.with_suffix('.json'),dict(**md,trials=ans.history,inner=ans.quadratics))
        write_npz(path,x=xc.reshape((n,)*3),fit_s=fit_s,h1=h1,h2=h2,**md)
        print(name,arm,ans.nfev,ans.nit,ans.stop,round(ans.initial_cost,4),round(ans.cost,4),
              'elapsed',round(cost,2),flush=True)
        del obj,ans
def paths():
    for n in (16,12):
        for target in TARGETS:
            for view in METHOD:
                yield n,target,view
def seal():
    files=[]
    for n,target,view in paths():
        pre=prefix(n,target,view)
        assert (WORK/'a'/f'{pre}_forecast.json').is_file()
        for arm in ARMS:
            path=WORK/'a'/f'{pre}_{arm}.npz'
            with np.load(path) as packet:
                assert packet['arm']==arm and packet['view']==view and packet['target']==target
                assert packet['original_defect']<=1e-5 and packet['x'].shape==(n,n,n)
                assert packet['h1'].shape==(4,24,2,4) and packet['h2'].shape==(24,4,4)
                assert all(np.isfinite(packet[s]).all() for s in ('x','fit_s','h1','h2'))
            files.append(path.name)
    write_json(WORK/'a'/'seal.json',dict(files=files,count=len(files),complete=True,closed=time.time()))
    print('sealed',len(files),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['mps','cpu'],default='mps')
    parser.add_argument('--device12',choices=['mps','cpu'],default=None)
    parser.add_argument('--device16',choices=['mps','cpu'],default=None)
    args=parser.parse_args()
    if (WORK/'a'/'seal.json').exists():raise SystemExit('A already sealed. Use a fresh work directory.')
    for n in (16,12):prior_cv(n)
    for k,(n,target,view) in enumerate(paths()):solve(n,target,view,getattr(args,f"device{n}") or args.device,k)
    seal()
