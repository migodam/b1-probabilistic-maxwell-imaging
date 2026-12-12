"""Train from the whitelisted official online packets. The split must be prepared separately."""
from contract import (np, HERE, OUT, TARGETS, ONLINE, METHODS, Calibration, OriginalState,
                      TONES, angle_mask, _BudgetReached, perf_counter)
import argparse
import json
import resource
from tempfile import TemporaryDirectory
from time import process_time
from fresnel_dbim import (LMOptions, FresnelDBIM, load_online, FresnelPorts)
from cie3d import (_ReceiverSubspace, _Fourier, fresnel_cie_block)


def power(cols):
    return np.sum(np.abs(cols)**2,axis=0,dtype=np.float64)


class CurrentBlock:
    """Air start, sourcewise PR+, exact real LS readout, fixed DPCS and native Fourier metric."""
    def __init__(self, model, keys, observed, truncation):
        freq = int(keys[0,0])
        self.backend = model.backend(freq)
        ports = FresnelPorts(model.geometry,keys,np,np.complex64)
        instrument = model.calibration.by_frequency[freq]
        self.block = fresnel_cie_block(ports,observed,instrument,self.backend.auxiliary,
                                       lambda z:self.backend.auxiliary(z,True))
        self.rec = _ReceiverSubspace(self.block,np,np.complex64,.1)
        self.fft = _Fourier((24,)*3,6,np) if truncation else None
        self.ws = (1/power(self.block.incident)).astype(np.float32)
        self.wd = (1/power(self.rec.data)).astype(np.float32)
        self.coef = self.glast = self.plast = None
        self.meta = dict(MHz=freq,dominant_ranks=self.rec.ranks.tolist(),
                         retained_coef_per_source=len(self.fft.indices)*3 if self.fft else 3*24**3)

    def decode(self, a):
        return self.fft.decode(a) if self.fft else a

    def encode(self, a):
        return self.fft.adjoint(a) if self.fft else a

    def stream_step(self,chi,folder,token):
        # Exactly the same PR+ iteration. Store histories on the external
        # task volume between sweeps so only one frequency's arrays are hot.
        path = folder/f"{token}.npz"
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                self.coef,self.glast,self.plast = z["u"],z["g"],z["p"]
        result = self.step(chi)
        np.savez(path,u=self.coef,g=self.glast,p=self.plast)
        self.coef = self.glast = self.plast = None
        return result

    def step(self,chi):
        r = self.rec
        jd = r.dpcs()
        delta = 0 if self.coef is None else r.project(self.decode(self.coef))
        j = jd + delta
        # q is the full Green field. All blocks use the very same dyadic stencil as the audit.
        in_air = not np.any(chi)
        # A_air=I. Only the final j after the line search needs a Green field.
        q = self.block.incident if in_air else self.block.incident + self.block.green(j)
        x = np.repeat(chi.ravel(),3)[:,None]
        d = np.where(r.mask,r.apply(j)-r.data,0)
        residual = j-x*q
        v = residual*self.ws
        grad = r.adjoint(d*self.wd) + v
        if np.any(x):
            grad -= self.block.green_adjoint(x*v)
        grad = self.encode(r.project(grad))
        p = -grad
        axes = tuple(range(grad.ndim-1))
        def dot(a,b):
            return np.sum((a.conj()*b).real,axis=axes,dtype=np.float64)
        if self.glast is not None:
            beta = np.maximum(0,dot(grad,grad-self.glast)/np.maximum(dot(self.glast,self.glast),1e-35))
            p += self.plast*beta.astype(np.float32)
            bad = dot(grad,p)>=0
            p[...,bad] = -grad[...,bad]
        slope = dot(grad,p)
        dj = r.project(self.decode(p))
        dq = 0 if in_air else self.block.green(dj)
        dd = np.where(r.mask,r.apply(dj),0)
        denom = power(dd)*self.wd + power(dj-x*dq)*self.ws
        alpha = np.divide(-slope,denom,out=np.zeros_like(slope),where=denom>0).astype(np.float32)
        if self.coef is None:
            self.coef = p*alpha
        else:
            self.coef += p*alpha
        self.glast, self.plast = grad, p
        f0 = float(np.sum(power(d)*self.wd + power(residual)*self.ws))
        j += dj*alpha
        q = q+self.block.green(j) if in_air else q+dq*alpha
        f1 = float(np.sum(power(d+dd*alpha)*self.wd + power(j-x*q)*self.ws))
        if not np.isfinite(f1) or f1>f0+1e-4*max(f0,1):
            raise ArithmeticError("Nonfinite or uphill projected current step")
        del d,residual,v,grad,p,dj,dq,dd,delta
        defect = j-jd
        locked = defect-r.project(defect)
        stats = dict(before=f0,after=f1,jd2=float(np.sum(power(jd))),
                     complementary2=float(np.sum(power(defect))),lock_leakage2=float(np.sum(power(locked))))
        num = np.sum(((q.conj()*j).real*self.ws).reshape(-1,3,len(self.ws)),axis=(1,2),dtype=np.float64)
        den = np.sum(((q.real*q.real+q.imag*q.imag)*self.ws).reshape(-1,3,len(self.ws)),
                     axis=(1,2),dtype=np.float64)
        return num,den,stats


def fit_current(model,keys,obs,method,start,deadline,best,history,limit,scratch):
    x = np.zeros((24,)*3,dtype=np.float32)
    blocks,stats = {},{}
    stage = "subspace"
    try:
        for f in np.unique(keys[:,0]):
            pos = keys[:,0] == f
            blocks[int(f)] = CurrentBlock(model,keys[pos],obs[pos],method=="tsom")
            stats[int(f)] = blocks[int(f)].meta
        for step in range(1,limit+1):
            stage = f"current_{step}"
            num,den = np.zeros(x.size),np.zeros(x.size)
            traces = {}
            for f,block in blocks.items():
                ni,di,traces[f] = block.stream_step(x,scratch,f) if limit>2 else block.step(x)
                num += ni
                den += di
                if f in (4000,5000,6250,7250):
                    print(f"current {step} {f}MHz elapsed={perf_counter()-start:.2f}s",flush=True)
            x = np.clip(num/np.maximum(den,1.e-30),0,7).reshape(x.shape).astype(np.float32)
            event = dict(event="current",step=step,frequencies=traces,elapsed_s=perf_counter()-start)
            history.append(event)
            if step==1:
                np.savez_compressed(scratch.parent/"first_auxiliary.npz",x=x)
            if step not in (1,2,4,8):
                continue
            stage = f"original_audit_{step}"
            material = np.stack([x,np.zeros_like(x)])
            prediction = np.empty_like(obs)
            residual = 0.
            for f in blocks:
                pos = keys[:,0] == f
                ports = FresnelPorts(model.geometry,keys[pos],np,np.complex128)
                state = ports.physical(x,model.backend(f),reciprocal=True)
                residual = max(residual,state.residual_max)
                prediction[pos] = model.calibration.by_frequency[f].map_wave(state.waveform,keys[pos,4])
            err = float(np.linalg.norm(prediction-obs)/np.linalg.norm(obs))
            end = perf_counter()
            eligible = end<deadline and err<best["err"] and residual<=1e-5
            history.append(dict(event="audit",step=step,eligible=eligible,elapsed_s=end-start,
                                train_rel=err,residual=residual))
            print(f"Training VIE audit {step} err={err:.6f} rho={residual:.2g}",flush=True)
            if eligible:
                best.update(material=material.copy(),fit=prediction,err=err,rho=residual,step=step,
                            time=end-start)
        stop = "iteration_limit"
    except _BudgetReached:
        stop = "time_budget_at_"+stage
    except ArithmeticError as exc:
        stop = str(exc)
    return stop,stats


def train(case,method,protocol):
    folder = OUT/protocol/case/method
    folder.mkdir(exist_ok=True,parents=True)
    receipt = folder/"fit.json"
    if receipt.is_file():
        print("Sealed",receipt,flush=True)
        return
    budget = 210. if protocol=="main" else 20.
    start,proc = perf_counter(),process_time()
    cal = Calibration.load(ONLINE/"calibration.json")
    deadline = start+budget
    if protocol=="main":
        keys,y,_ = load_online(ONLINE,case,cal)
    else:
        with np.load(OUT/"split"/f"{case}.npz",allow_pickle=False) as pkt:
            keys,y = pkt["keys"],pkt["waveform"]
            assert np.all(keys[:,0]==4000) and np.all(angle_mask(keys)=="train")
    assert np.all(keys[:,4]==0)
    print(f"Fit {protocol}/{case}/{method} from {len(y)} PP observations",flush=True)
    options = LMOptions(steps=18 if protocol=="main" else 2,cg_steps=10,loss_max=0.,
                        ridge=5e-5,smoothness=1e-3,budget_seconds=max(0.,deadline-perf_counter()))
    factory = lambda f,g:OriginalState(f,g,deadline)
    model = FresnelDBIM(cal.geometry(24,.16),cal,factory,xp=np,dtype=np.complex64,options=options)
    best = dict(material=np.zeros((2,24,24,24)),fit=np.zeros_like(y),
                step=0,err=1.,rho=0.,time=0.)
    history,stats = [],{}
    if method == "dbim":
        def keep(x,p,ev):
            elapsed = perf_counter()-start
            if ev["event"]=="accepted" and elapsed<budget:
                best.update(material=x,fit=p,err=float(np.linalg.norm(p-y)/np.linalg.norm(y)),
                            rho=ev["original_vie_residual_max"],step=best["step"]+1,time=elapsed)
        result = model.fit(keys,y,enforce_contract=protocol=="main",on_checkpoint=keep)
        history,stop = result.history,result.stop_reason
    else:
        with TemporaryDirectory(dir=folder,prefix="scratch_pr_") as temp:
            stop,stats = fit_current(model,keys,y,method,start,deadline,best,history,
                                     8 if protocol=="main" else 2,OUT/temp)
    dt,cp = perf_counter()-start,process_time()-proc
    with (folder/"training.partial").open("wb") as stream:
        np.savez_compressed(stream,material=best.pop("material"),keys=keys,waveform=best.pop("fit"))
    (folder/"training.partial").replace(folder/"training.npz")
    meta = dict(protocol=protocol,case=case,method=method,device="CPU",calibration_id=cal.id,
                training_rows=len(y),training_MHz=np.unique(keys[:,0]).tolist(),budget=budget,selected=best,
                fit_seconds=dt,fit_cpu_seconds=cp,stop=stop,history=history,subspaces=stats,
                accounting={f:b.counts for f,b in model.backends.items()},
                process_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    tmp = receipt.with_suffix(".part")
    tmp.write_text(json.dumps(meta,default=lambda z:z.item(),allow_nan=False)+"\n")
    tmp.replace(receipt)
    print(f"Closed {protocol}/{case}/{method} at {dt:.2f} s {stop}, selected {best}",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol",choices=("main","angles"))
    p.add_argument("case",choices=TARGETS)
    p.add_argument("method",choices=METHODS)
    a = p.parse_args()
    train(a.case,a.method,a.protocol)
