"""P5-v2 zero-shot Fresnel. Only legal PP packets, instrument and geometry are read."""
import os
for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import gc
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np
import scipy
from scipy.fft import ifftn
from scipy.ndimage import zoom
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
PROJECT = RESEARCH.parent
DEFAULT_WORK = PROJECT/".artifacts"/HERE.parent.name/"fresnel"
DEFAULT_ONLINE = PROJECT/".artifacts/port_maxwell_gpu_fresnel_20261207/online_verified/iop_processed"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(RESEARCH/"port_maxwell_gpu_fresnel_20261207/refine"))
from implicit import ImplicitPrior
from kernel3 import Kernel3
from fresnel_dbim import (Calibration, FIT_MHZ, FresnelPorts, wave_number, _cg, load_online,
                          save_predictions)

TARGETS = ("target-01", "target-03")
ARMS = ("C", "B")
WIDTH = .160
DIDX = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])
clock = time.perf_counter
BUDGET = 210.


def emit(path, data):
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
    pending.replace(path)


def read(path):
    return json.loads(path.read_text())


def setup(device):
    global xp, lu_factor, lu_solve, cuda
    cuda = device == "cuda"
    if cuda:
        import cupy as xp
        from cupyx.scipy.linalg import lu_factor, lu_solve
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        import numpy as xp
        from scipy.linalg import lu_factor, lu_solve


def sync():
    if cuda:
        xp.cuda.get_current_stream().synchronize()
        torch.cuda.synchronize()


def host(v):
    return xp.asnumpy(v) if cuda else np.asarray(v)


def memory():
    # Peak resident memory of this process. ru_maxrss differs between Linux and macOS.
    physical = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform=="darwin" else 1024)
    return dict(process_peak_MiB=physical/2**20, load_1_5_15=list(os.getloadavg()),
                cupy_pool_MiB=xp.get_default_memory_pool().total_bytes()/2**20 if cuda else 0,
                torch_peak_MiB=torch.cuda.max_memory_allocated()/2**20 if cuda else 0)


def cpu_guard():
    if cuda or sys.platform != "darwin":
        return
    import subprocess
    text = subprocess.check_output(["vm_stat"], text=True)
    stats = {q.split(":")[0]: int(q.split(":")[1].strip(". ")) for q in text.splitlines()[1:] if ":" in q}
    reclaimable = sum(stats.get(k,0) for k in ["Pages free","Pages inactive","Pages speculative"])
    page_bytes = int(os.sysconf("SC_PAGE_SIZE"))
    if reclaimable*page_bytes < 3 * 1024**3:
        raise MemoryError("Less than 3 GiB available for a serial solve. Resume when free.")


def smooth(x):
    g = 5e-5 * x
    for i in range(3):
        lo, hi = [slice(None)]*3, [slice(None)]*3
        lo[i], hi[i] = slice(None, -1), slice(1, None)
        d = np.diff(x, axis=i)
        g[tuple(lo)] -= 1e-3*d
        g[tuple(hi)] += 1e-3*d
    return g/x.size


def top(v, cap, lower=0.):
    idx = np.flatnonzero(v.ravel() > lower)
    return idx[np.argsort(-v.ravel()[idx], kind="stable")[:cap]]


def project(x):
    coarse = len(x)==12
    idx = top(x, 256 if coarse else 768, np.nextafter(.01 if coarse else .02, -np.inf))
    z = np.zeros_like(x)
    z.ravel()[idx] = np.minimum(x.ravel()[idx], 7)
    return z


def restrict(field, ids):
    return xp.ascontiguousarray(field.reshape(len(field),3,-1).transpose(0,2,1)[:,ids,:]).reshape(
        len(field), 3*len(ids))


class Frequency:
    """Current-space direct solve at nonzero-contrast sites; no geometry hard-coding."""
    def __init__(self, geometry, calibration, keys):
        self.f = int(keys[0,0])
        self.inst = calibration.by_frequency[self.f]
        self.port = FresnelPorts(geometry, keys, xp, np.complex128)
        n = geometry.n
        kernel = Kernel3(n, side=WIDTH, k=wave_number(self.f))
        self.table = xp.asarray(np.ascontiguousarray(ifftn(kernel.hat, axes=(0,1,2))[...,DIDX]))
        self.xyz = xp.asarray(np.indices((n,)*3, dtype=np.int32).reshape(3,-1).T)
        self.count = dict(lu=0, rx=0, tx=0, corrections=0, green_blocks=0, fp64_audit=0)

    def green(self, row, col):
        self.count["green_blocks"] += 1
        d = (self.xyz[row,None] - self.xyz[None,col]) % len(self.table)
        g = self.table[tuple(xp.moveaxis(d,-1,0))]
        return g.transpose(0,2,1,3).reshape(3*len(row), 3*len(col))

    def solve(self, lu, g, chi, field):
        rhs = chi*field.T
        def direct(q):
            return lu_solve(lu, xp.asfortranarray(q,dtype=xp.complex64)).astype(xp.complex128)
        j = direct(rhs)
        scale = xp.maximum(xp.linalg.norm(rhs,axis=0), 1e-30)
        for k in range(3):
            defect = rhs - j + chi*(g@j)
            self.count["fp64_audit"] += len(field)
            err = float((xp.linalg.norm(defect,axis=0)/scale).max())
            if err < 2e-7 or k==2:
                break
            j += direct(defect)
            self.count["corrections"] += len(field)
        if not np.isfinite(err) or err > 1e-5:
            raise ArithmeticError(f"Unqualified state at {self.f} MHz: {err:g}")
        return j, err

    def audit(self,x):
        p = self.port
        ids = np.flatnonzero(x)
        if not len(ids):
            return None, None, np.zeros(len(p.keys),complex), 0.
        chi = xp.asarray(np.repeat(x.ravel()[ids],3)[:,None])
        g = self.green(ids,ids)
        a = xp.asfortranarray(-chi*g,dtype=xp.complex64)
        a[xp.diag_indices(len(a))] += 1
        lu = lu_factor(a, overwrite_a=True)
        self.count["lu"] += 1
        j, err = self.solve(lu,g,chi,restrict(p.rx_incident,ids))
        self.count["rx"] += j.shape[1]
        rect = j.T @ restrict(p.tx_incident,ids).T
        wave = host(p.rx_scale * rect[p._receive_rows,p._source_rows])
        return lu, j, wave, err

    def fields(self,x,w,state):
        p = self.port
        ids = np.flatnonzero(x)
        lu, rx_j, _, err = state
        tx,rx = restrict(p.tx_incident,w), restrict(p.rx_incident,w)
        if len(ids):
            idx = np.searchsorted(w,ids)
            assert np.array_equal(w[idx],ids)
            ci = (3*idx[:,None]+np.arange(3)).ravel()
            chi = xp.asarray(np.repeat(x.ravel()[ids],3)[:,None])
            g = self.green(w,ids)
            j,e = self.solve(lu,g[ci],chi,tx[:,ci])
            self.count["tx"] += j.shape[1]
            err = max(err,e)
            tx += (g@j).T
            rx += (g@rx_j).T
        def pack(a):
            return xp.ascontiguousarray(a.reshape(len(a),len(w),3).transpose(0,2,1))
        return pack(tx), pack(rx), err

    def pull(self,r,norm):
        g = self.inst.gain_pp*self.inst.fit_weight/norm
        return xp.asarray(g*r.conj() if self.inst.conjugate_model else g.conjugate()*r)


class Timeout(Exception):
    pass


class Stage:
    def __init__(self, n, cal, keys, y, start, arm, out, device):
        self.n, self.start, self.arm, self.out = n, start, arm, out
        self.deadline = start + (45. if n==12 else BUDGET)
        self.cal, self.y = cal, y
        self.geometry = cal.geometry(n,WIDTH)
        self.parts = {int(f): np.flatnonzero(keys[:,0]==f) for f in np.unique(keys[:,0])}
        self.by = {f:Frequency(self.geometry,cal,keys[ix]) for f,ix in self.parts.items()}
        self.weight = np.array([cal.by_frequency[int(f)].fit_weight for f in keys[:,0]])
        self.norm = np.linalg.norm(self.weight*y)
        self.prior = ImplicitPrior(n=n,upper=7.,device=device) if n==24 and arm=="B" else None
        self.cost = dict(build_s=clock()-start, direction_s=0., neural_s=0., filter_s=0., audit_s=0.)
        self.trace, self.accepted = [], []
        self.calls = dict(air_jh=0,jv=0,jh=0,inr=0)

    def check(self,stage):
        if clock() >= self.deadline:
            raise Timeout(stage)

    def objective(self,x,states):
        wave = np.empty_like(self.y,dtype=complex)
        for f, ix in self.parts.items():
            eng = self.by[f]
            wave[ix] = eng.inst.map_wave(states[f][2], eng.port.pol)
        r = self.weight*(wave-self.y)/self.norm
        rel = float(np.linalg.norm(r))
        if not np.isfinite(rel):
            raise ArithmeticError("nonfinite physical objective")
        return .5*float(rel**2+np.vdot(x,smooth(x))), rel, wave, r

    def tested(self, x, event):
        tick = clock()
        states = {}
        try:
            for f, eng in self.by.items():
                self.check(f"audit_before_{f}")
                states[f] = eng.audit(x)
            value,rel,wave,r = self.objective(x,states)
            sync()
            event.update(value=value,fit_rel=rel,max_residual=max(s[3] for s in states.values()))
            self.check("after_full_audit")
            return states, value, rel, wave, r
        finally:
            sync()
            event.update(audit_s=clock()-tick, elapsed_s=clock()-self.start, ntones=len(states))
            self.cost["audit_s"] += event["audit_s"]

    def record(self, x, tested, event, label):
        states, value, rel, wave, _ = tested
        sync()
        row = dict(step=len(self.accepted), kind=label, grid=self.n,
                   elapsed_s=clock()-self.start,cpu_s=time.process_time()-self.cpu,
                   max_residual=max(q[3] for q in states.values()),objective=value,fit_rel=rel,
                   support=int(np.count_nonzero(x)),peak=float(x.max()))
        if label != "air":
            self.check("before_acceptance")
        self.accepted.append(row)
        event["accepted"] = True
        if self.n==24:
            np.savez(self.out/f"step{row['step']:02d}.npz", x=x, fit=wave)
        print(json.dumps(dict(target=self.out.parent.name,arm=self.arm,**row)),flush=True)
        self.selected = (x.copy(), wave.copy())

    def workset(self,x,r):
        if self.n==12:
            return np.arange(x.size)
        score = -smooth(x)
        for f, eng in self.by.items():
            self.check(f"working_set_{f}")
            p = eng.port
            score -= host(p.jh(p.tx_incident,p.rx_incident,eng.pull(r[self.parts[f]],self.norm)).real)
            self.calls["air_jh"] += 1
        score[x>0] = 0
        ids = np.flatnonzero(x)
        return np.union1d(ids,top(score,1152-len(ids)))

    def direction(self,x,states,r,mu,log):
        w = self.workset(x,r)
        log.update(working_size=len(w), tangent_residual=0.)
        if not len(w):
            return None,mu
        grad = smooth(x).ravel()[w]
        fields = {}
        for f,eng in self.by.items():
            self.check(f"tangent_{f}")
            tx,rx,e = eng.fields(x,w,states[f])
            fields[f] = tx,rx
            log["tangent_residual"] = max(log["tangent_residual"], e)
            grad += host(eng.port.jh(tx,rx,eng.pull(r[self.parts[f]],self.norm)).real)
            self.calls["jh"] += 1
        active = x.ravel()[w]
        free = ((active>0)|(grad<0)) & ((active<7)|(grad>0))
        rhs = -free.astype(float)*grad
        rr = np.vdot(rhs,rhs)
        if rr <= np.finfo(float).tiny:
            return None,mu

        def data(z):
            self.check("normal_product")
            out = xp.zeros(len(w),dtype='float64')
            d = xp.asarray(z)
            for f, eng in self.by.items():
                tx,rx = fields[f]
                raw = eng.port.jv(tx,rx,d)
                i = eng.inst
                signal = (raw.conj() if i.conjugate_model else raw)*i.gain_pp*i.fit_weight/self.norm
                out += eng.port.jh(tx,rx,eng.pull(signal,self.norm)).real
                self.calls["jh"] += 1
                self.calls["jv"] += 1
            return host(out)

        def normal(z):
            vector = np.zeros_like(x)
            vector.ravel()[w] = z
            return (data(z)+smooth(vector).ravel()[w])*free

        if mu is None:
            mu = .05*max(float(np.vdot(rhs,normal(rhs))/rr),np.finfo(float).eps)

        def update(mu,attempt,event):
            tic = clock()
            try:
                d,it,err = _cg(np,lambda v: normal(v)+mu*v,rhs,12,.08)
                z = x.copy()
                z.ravel()[w] += d
                z = np.clip(z,0,7)
                event.update(cg_steps=it,cg_res=float(err))
            finally:
                self.cost["direction_s"] += clock()-tic
            if self.prior is None or attempt==2:
                event["kind"] = "fallback" if self.prior is not None else "physical"
                return project(z)
            self.check("before_INR")
            tick = clock()
            q = self.prior.prox(z)-z
            self.calls["inr"] += 1
            self.cost["neural_s"] += clock()-tick
            event.update(kind="INR",inr=self.prior.last.copy())
            b = q.ravel()[w]
            tick = clock()
            try:
                u,it,err = _cg(np,lambda v:data(v)+mu*v,mu*b,8,.05)
                ratio = min(1.,.7*np.linalg.norm(z-x)/max(np.linalg.norm(u),1e-30)) * .5**attempt
                event.update(filter_steps=it,filter_rel=float(err),gain=float(ratio),
                             working_prior_norm=float(np.linalg.norm(b)),
                             applied_prior_norm=float(ratio*np.linalg.norm(u)))
                z.ravel()[w] += ratio*u
                return project(np.clip(z,0,7))
            finally:
                self.cost["filter_s"] += clock()-tick
        return update,float(mu)

    def solve(self,cpu,seed=None):
        self.cpu = cpu
        x = np.zeros((self.n,)*3)
        s = {f:e.audit(x) for f,e in self.by.items()}
        curr = (s, *self.objective(x,s))
        self.record(x,curr,{},"air")
        self.stop = "step_limit"
        mu = None
        try:
            if seed is not None:
                event = dict(step="seed",trials=[dict(accepted=False,kind="seed")])
                self.trace.append(event)
                trial = event["trials"][0]
                candidate = self.tested(seed,trial)
                if candidate[1] < curr[1] and candidate[2] < curr[2]:
                    self.record(seed,candidate,trial,"seed")
                    x,curr = seed,candidate
                del candidate
            for step in range(10 if self.n==12 else 20):
                event = dict(step=step+1,trials=[])
                self.trace.append(event)
                tick = clock()
                try:
                    update,mu = self.direction(x,curr[0],curr[4],mu,event)
                finally:
                    self.cost["direction_s"] += clock()-tick
                if update is None:
                    self.stop = "projected_stationary"
                    break
                for attempt in range(3):
                    self.check("pre_trial")
                    rec = dict(attempt=attempt,damping=mu,accepted=False)
                    event["trials"].append(rec)
                    z = update(mu,attempt,rec)
                    rec["new_sites"] = int(np.sum((z>0)&(x==0)))
                    try:
                        candidate = self.tested(z,rec)
                    except ArithmeticError as exc:
                        rec["error"] = str(exc)
                        mu *= 4
                        continue
                    if candidate[1] < curr[1] and candidate[2] < curr[2]:
                        self.record(z,candidate,rec,rec["kind"])
                        x,curr = z,candidate
                        mu *= .5
                        break
                    del candidate
                    mu *= 4
                else:
                    self.stop = "no_decrease"
                    break
                del update
        except Timeout as fault:
            self.stop = "deadline_"+str(fault)
        except ArithmeticError as fault:
            self.stop = "numerical_"+str(fault)
        sync()
        return (*self.selected, dict(stop=self.stop, accepted=self.accepted, trace=self.trace,
                                    timing=self.cost,calls=self.calls,
                                    ledger={str(f):e.count for f,e in self.by.items()},
                                    elapsed_s=clock()-self.start,resources=memory()))


def release():
    gc.collect()
    if cuda:
        xp.get_default_memory_pool().free_all_blocks()
        torch.cuda.empty_cache()


def fit(base,online,target,arm,device):
    out = base/target/arm
    out.mkdir(parents=True,exist_ok=True)
    if (out/"fit.json").exists():
        return
    cpu_guard()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    sync()
    start, cpu, stamp = clock(), time.process_time(), time.time()
    before = memory()
    cal = Calibration.load(online/"calibration.json")
    keys,y,_ = load_online(online,target,cal)
    assert np.all(np.isfinite(y))
    low = keys[:,0] <= 5000
    coarse = Stage(12,cal,keys[low],y[low],start,arm,out,device)
    x0,_,log0 = coarse.solve(cpu)
    np.savez(out/"coarse.npz",x=x0)
    del coarse
    release()
    seed = project(zoom(x0,2,order=1))
    fine_start = clock()
    fine = Stage(24,cal,keys,y,start,arm,out,device)
    fine.cost["build_s"] = clock()-fine_start
    x,wave,log = fine.solve(cpu,seed)
    sync()
    elapsed = clock()-start
    receipt = dict(arm=arm,target=target,budget=BUDGET,fit_s=elapsed,overrun_s=max(0.,elapsed-BUDGET),
                   cpu_s=time.process_time()-cpu,start_epoch=stamp,calibration_id=cal.id,
                   device=device,os=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,
                   torch=torch.__version__, cupy=xp.__version__ if cuda else None,
                   gpu=torch.cuda.get_device_name(0) if cuda else None,
                   start_resources=before,nfit=len(y),coarse=log0,fine=log)
    np.savez(out/"fit.npz",x=x,keys=keys,waveform=wave)
    emit(out/"fit.json",receipt)
    print("fit ended",target,arm,elapsed,log["stop"],flush=True)
    del fine
    release()


def predict(online,out,target,step):
    tick,cpu = clock(),time.process_time()
    cal = Calibration.load(online/"calibration.json")
    geometry = cal.geometry(24,WIDTH)
    with np.load(online/f"{target}_predict_keys.npz") as design:
        assert set(design.files)=={"keys"}
        keys = design["keys"]
    with np.load(out/f"step{step:02d}.npz") as prior:
        x = prior["x"]
    wave = np.empty(len(keys),complex)
    log = []
    for f in np.unique(keys[:,0]):
        start = clock()
        ix = np.flatnonzero(keys[:,0]==f)
        query = keys[ix]
        aux = query.copy()
        aux[:,4] = 0
        unique, inv = np.unique(np.vstack((query,aux)),axis=0,return_inverse=True)
        a,b = np.split(inv.ravel(),2)
        eng = Frequency(geometry,cal,unique)
        _,_,y,err = eng.audit(x)
        wave[ix] = eng.inst.map_wave(y[a],query[:,4],y[b])
        sync()
        log.append(dict(f=int(f),max_residual=err,seconds=clock()-start,counts=eng.count))
        del eng
    save_predictions(out/f"held{step:02d}.npz",keys,wave)
    return dict(step=step,seconds=clock()-tick,cpu_s=time.process_time()-cpu,tones=log)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--online",type=Path,default=DEFAULT_ONLINE)
    ap.add_argument("--work",type=Path,default=DEFAULT_WORK)
    ap.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args = ap.parse_args()
    base = args.work
    base.mkdir(parents=True, exist_ok=True)
    if (base/"all_sealed.json").exists():
        print("Already sealed; use another --work directory to repeat.")
        return
    start = time.time()
    setup(args.device)
    for i,target in enumerate(TARGETS):
        for arm in (ARMS if not i else ARMS[::-1]):
            fit(base,args.online,target,arm,args.device)
    seals = []
    for target in TARGETS:
        rows = {a:read(base/target/a/"fit.json") for a in ARMS}
        assert all(v["device"]==args.device for v in rows.values())
        steps = {a:len(v["fine"]["accepted"])-1 for a,v in rows.items()}
        common = min(steps.values())
        for arm in ARMS:
            path = base/target/arm
            if not (path/"sealed.json").exists():
                predictions = [predict(args.online,path,target,k)
                               for k in sorted({steps[arm],common},reverse=True)]
                seal = dict(target=target,arm=arm,primary=steps[arm],common=common,predictions=predictions)
                emit(path/"sealed.json",seal)
            seals.append(read(path/"sealed.json"))
            print("sealed",target,arm,steps[arm],common,flush=True)
    emit(base/"all_sealed.json",dict(start_epoch=start,end_epoch=time.time(),entries=seals))


if __name__=="__main__":
    main()
