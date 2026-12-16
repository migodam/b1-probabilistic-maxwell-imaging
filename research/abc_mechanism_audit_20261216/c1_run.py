"""Paper C1, exposed fixtures. Use 'all' to fit and score, 'verify' for sealed arrays.

Output defaults to this study and .artifacts/<study>/c. Set C1_OUTPUT to a fresh
study directory and C1_RUN to a fresh evidence directory for a separate replay.
No predictions can be overwritten after sealing.
"""
import os
for key in ("VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import argparse, csv, hashlib, inspect, json, resource, sys, time
from pathlib import Path
from itertools import product

sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent
R = P.parents[1]
C = P.parent / "paper_c_interventions_20261215"
F = P.parent / "tmtt_active_calibration_flagship_20261213"
CC = R / ".artifacts" / C.name
FF = R / ".artifacts" / F.name
W = Path(os.environ.get("C1_RUN", R / ".artifacts" / P.name / "c")).resolve()
OUT = Path(os.environ.get("C1_OUTPUT", P)).resolve()
DATA = OUT / "data"
LOCK = W / "fits.lock.json"
os.environ["PAPERC_OUT"] = str(W)
os.environ["PAPERC_TABLES"] = str(DATA)
sys.path.insert(0, str(C))
import numpy as np
import rfcore as rf
import fixed_lc as fl
import prospective as pr
from certificate import bound

KEYS = tuple(rf.KEYS)
EPS = 6e-4
LOSSES = (0,6,15)
BIASES = [("exact",0)] + list(product(("C","L"),(-500,-200,-100,-50,-10,10,50,100,200,500)))
METHODS = ("ring","forced4","adaptive","mixed5","known5")

def folder(part, bp):
    return f"{part}{bp:+05d}"

def tic():
    return time.perf_counter(),time.process_time()

def elapsed(t):
    return dict(wall_s=time.perf_counter()-t[0], cpu_s=time.process_time()-t[1])

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform=="darwin" else 1024)

def write(name, rows):
    rows=list(rows)
    assert rows, name
    with (DATA/name).open("w",newline="") as f:
        c=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        c.writeheader()
        for r in rows:
            c.writerow({k:("NA" if v is None or (isinstance(v,float) and np.isnan(v)) else v)
                        for k,v in r.items()})

def table(file):
    with file.open() as f:
        return list(csv.DictReader(f))

def inputs():
    paths=[C / (name+".py") for name in ("rfcore","fixed_lc","prospective","certificate","minimum")]
    paths += [C/"evidence"/(s+".csv") for s in ("observations","new","new_audit","minimum")]
    paths += [F/"evidence"/(s+".csv") for s in ("observations","classical")]
    paths += [F/(s+".py") for s in ("classical","engine","arrays/_tmtt_intrinsic")]
    ids={a["observation_id"] for a in table(C/"evidence/observations.csv") if a["dataset"]=="paper_c_loss_20261215"}
    assert ids=={name for name,j,loss in pr.names()} and len(ids)==36
    paths += [CC/s/(i+".npz") for s,i in product(("legal","truth","pred"),sorted(ids))]
    paths += [CC/"truth"/(i+".npz") for i in KEYS]
    paths += [CC/s/f"c1_{i}_five_1_0.npz" for s,i in product(("legal","pred"),KEYS)]
    paths += [FF/"kits"/s/(i+"_reciprocal.npz") for s,i in product(("input","prediction","truth"),KEYS)]
    rows = [dict(file=p.relative_to(R).as_posix(),bytes=p.stat().st_size,
                 blake2b_128=hashlib.blake2b(p.read_bytes(),digest_size=16).hexdigest()) for p in sorted(paths)]
    write("C1_inputs.csv",rows)
    print("C1 inputs",len(rows),flush=True)

def physical_load(part,bp):
    # Dimensionless shunts at 50 ohm. Use the exact archived arrays at the origin.
    z=pr.YL[:,3].copy()
    d=bp/1e4
    if part=="C":
        z[:,0,0]=.95+.47j*pr.RATIO*(1+d)
    elif part=="L":
        z[:,1,1]=.95-.47j/(pr.RATIO*(1+d))
    else:
        assert part=="exact" and d==0
    assert np.linalg.eigvalsh((z+rf.t(z.conj()))/2).min()>.479999999999
    return z

def source(seed):
    """Replay only the physical forward channel for the fourth load.

    Random draws reproduce prospective.circuit. No labels, target differences
    or blind waves are read or returned. Skip the second DUT's RNG segment.
    """
    r=np.random.default_rng(seed)
    I=np.eye(2)
    grid=pr.GRID
    w=2*np.pi*grid[:,None,None]*1e9
    def shunt(g,p):
        return (g+1j*w*50.e-12*p)*pr.LAP
    def diag(v):
        return v*I
    z=r.uniform(.82,1.22,2)
    length=r.uniform(.12,.48,2)
    theta=(r.uniform(.08,.24,2)*np.sqrt(grid[:,None,None])+1j*w*np.sqrt(r.uniform(1.9,2.6,2))/299792458)*length
    a=diag(1/(z*np.tanh(theta)))
    b=-diag(1/(z*np.sinh(theta)))
    yi=a+shunt(r.uniform(.002,.025),r.uniform(.004,.08))
    yo=a+shunt(r.uniform(.002,.025),r.uniform(.004,.08))
    yo+=I*(r.uniform(.003,.03,2)+1j*w*50.e-12*r.uniform(.03,.21,2))
    def base_draw():
        L=r.uniform(.7,5.8,2)*1e-9
        C=r.uniform(.55,3.1,2)*1e-12
        R=r.uniform(12,63,2)
        Y=diag(r.uniform(.32,1.3,2)+50/(R+1j*w*L+1/(1j*w*C)))
        return Y+shunt(r.uniform(.03,.38),r.uniform(.05,.5))
    base=base_draw()
    r.random(10)  # 2+2+2+2+1+1 draws used by source's second DUT
    shape=(len(grid),7,2,2)
    noise=(r.normal(size=shape)+1j*r.normal(size=shape))*1e-4/np.sqrt(2)
    def solve_lc(load):
        A=rf.block(yi+I,b,b,yo+(base+load))
        rhs=np.broadcast_to(np.vstack([2*I,0*I]),(len(grid),4,2))
        return np.linalg.solve(A,rhs)[:,:2,:]-I
    return solve_lc,noise

def rel(x,y):
    return np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-300)

def acquire():
    # Only the acquired fourth LC wave is new, all other states are legal slices of the file.
    rows=[]
    for j in range(12):
        solve_lc,noise=source(610121+j)
        for part,bp in BIASES:
            load=physical_load(part,bp)
            lc=solve_lc(load)
            for loss in LOSSES:
                name=f"new_{j:02d}_{loss:02d}"
                y=10**(-loss/10)*lc+noise[:,5]
                if not bp:
                    with np.load(CC/"legal"/(name+".npz")) as z:
                        orig=z["W"][:,5]
                        assert np.array_equal(z["s"],pr.RATIO)
                    assert rel(y,orig)<1.e-13
                    rows.append(dict(id=name,seed=610121+j,lc_replay_rel=rel(y,orig),
                                     lc_replay_max=np.max(abs(y-orig))))
                    y=orig
                tag=folder(part,bp)
                d=W/"legal"/tag
                d.mkdir(exist_ok=True,parents=True)
                rf.save(d/(name+".npz"),lc=y,Y4=load)
    write("C1_replay.csv",rows)

# Instrument only counters. The original routine determines all trial accepts and rejects.
CHART=inspect.getsource(rf.chart)
MARKER="ok=test<=cost[active]*(1+1e-12)+1e-27"
assert CHART.count(MARKER)==1
class Count:
    def reset(self):
        self.attempts=self.denied=self.exhausted=0
    def record(self,ok,index):
        self.attempts+=len(ok)
        n=int(np.count_nonzero(~ok))
        self.denied+=n
        if index==9:
            self.exhausted+=n
CNT=Count()
scope=dict(vars(rf),_record=CNT.record)
exec(CHART.replace(MARKER,MARKER+"\n            _record(ok,j)"),scope)
chart=fl.chart=scope["chart"]

def readout(m,w0,wt,test):
    q=rf.decode(m,rf.sym(wt))
    return q-rf.decode(m,rf.sym(w0)), rf.wave(m,q+test)

def hybrid_load(lc):
    n=len(lc)
    return np.concatenate([np.broadcast_to(rf.standards(2)[:4],(n,4,2,2)),lc[:,None]],axis=1)

def five_mixed(common,lc,label,wt,test,load):
    w=np.concatenate([common,label[:,None],lc[:,None]],axis=1)
    # Same diagonal-label initializer used in prospective. The off-diagonal term stays real and fixed.
    m=chart(hybrid_load(load),w,initial=rf.seed(rf.standards(2),rf.sym(w)))
    return m,*readout(m,common[:,0],wt,test)

def forced(common,lc,wt,test):
    x=np.concatenate([common,lc[:,None]],axis=1)
    m,alt=fl.fit_lc(pr.RATIO,x)
    return x,m,alt,*readout(m,common[:,0],wt,test)

def control(common,lc,wt,test,get_label):
    x,m,alt,y,h=forced(common,lc,wt,test)
    t=tic()
    _,ok,lower,_=bound(alt,pr.YL,x,pr.RATIO,EPS)
    norm=fl.snorm(m)
    allow=ok & (norm<=1)
    cost=elapsed(t)
    n=~allow
    yy,hh,mm=y.copy(),h.copy(),m.copy()
    if n.any():
        mm[n],yy[n],hh[n]=five_mixed(common[n],lc[n],get_label(n),wt[n],test[n],pr.YL[n,3])
    return dict(m=m,alt=alt,issue=allow,lower=lower,primary=norm,
                m_adaptive=mm,adaptive=yy,adaptive_h=hh),cost

def count_times(base,name,n,n5,n4,started,ctrl=None):
    # Count block forward maps per frequency (1 chart prediction = all standards).
    a=elapsed(started)
    return dict(**base,method=name,N=n,**a,diag_cpu_s=0. if not ctrl else ctrl["cpu_s"],
                diag_wall_s=0. if not ctrl else ctrl["wall_s"],rss_MiB_process_max=rss(),
                gn_steps=3*(n5+n4),chart_current=3*(n5+n4),chart_trial=CNT.attempts,
                gn_reject=CNT.denied,gn_no_step=CNT.exhausted,
                cert_wave=n4 if name=="adaptive" else 0,pred_wave=n5+n4,
                fwd_blocks=3*(n5+n4)+CNT.attempts+(n4 if name=="adaptive" else 0)+n5+n4,
                timeout=0,final_stage="predicted")

def predict():
    records=[]
    saved=[]
    for part,bp in BIASES:
        started=tic()
        tag=folder(part,bp)
        d=W/"pred"/tag
        d.mkdir(parents=True,exist_ok=True)
        for name,j,loss in pr.names():
            base=dict(id=name,part=part,bias_bp=bp,loss_dB=loss)
            z=rf.unpack(CC/"legal"/(name+".npz"))
            W0=z["W"]
            test=z["hold"]
            common=W0[:,:3]
            wt=W0[:,6]
            lc=rf.unpack(W/"legal"/tag/(name+".npz"))
            w4=lc["lc"]
            n=len(w4)
            def get_label(mask):
                return W0[mask,3]
            CNT.reset()
            t=tic()
            # The online policy is determined before supplementary data are accessed.
            out,diag=control(common,w4,wt,test,get_label)
            records.append(count_times(base,"adaptive",n,int(sum(~out["issue"])),n,t,diag))
            CNT.reset()
            t=tic()
            _,m,a,out["forced4"],out["forced4_h"]=forced(common,w4,wt,test)
            records.append(count_times(base,"forced4",n,0,n,t))
            assert np.array_equal(m,out["m"]) and np.array_equal(a,out["alt"])
            # Store both prospective predictions for the separate offline orientation diagnostic.
            out["alt_y"],out["alt_h"]=readout(a,common[:,0],wt,test)
            out["label_first"]=rf.wave(m,pr.LABEL)
            out["label_other"]=rf.wave(a,pr.LABEL)
            CNT.reset()
            t=tic()
            mr=chart(rf.standards(2),W0[:,:5])
            out["ring"],out["ring_h"]=readout(mr,common[:,0],wt,test)
            records.append(count_times(base,"ring",n,n,0,t))
            out["m_ring"]=mr
            for tag5,load in (("mixed5",pr.YL[:,3]),("known5",lc["Y4"])):
                CNT.reset()
                t=tic()
                out["m_"+tag5],out[tag5],out[tag5+"_h"]=five_mixed(common,w4,W0[:,3],wt,test,load)
                records.append(count_times(base,tag5,n,n,0,t))
            for k,v in out.items():
                assert np.isfinite(v).all(),(base,k)
            file=d/(name+".npz")
            rf.save(file,**out)
            saved.append(dict(**base,path=file.relative_to(W).as_posix(),n=n,issued=int(out["issue"].sum())))
        if bp==0:
            counts=[sum(r["issued"] for r in saved if r["loss_dB"]==k) for k in LOSSES]
            print("C1 baseline",counts,flush=True)
            assert counts==[835,271,0],counts
        print("C1",tag,elapsed(started),flush=True)
    assert len(saved)==len(BIASES)*36
    write("C1_fit_cost.csv",records)
    (W/"fit_cost.csv").write_bytes((DATA/"C1_fit_cost.csv").read_bytes())
    lock=dict(decision="smaller spectral norm <= 1 and other lower > 1+1e-9",
              epsilon=EPS,unix=time.time(),n=len(saved),files=saved)
    LOCK.write_text(json.dumps(lock,indent=2)+"\n")

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("stage",choices=("all","manifest","fit","verify","plots"))
    task=arg.parse_args().stage
    # Do not import the fit module a second time in the scorer.
    sys.modules["c1_run"]=sys.modules[__name__]
    phases=[]
    def stage(label,fn):
        t=tic()
        fn()
        phases.append(dict(stage=label,**elapsed(t),max_rss_MiB=rss(),timeout=0))
        print("C1",phases[-1],flush=True)
    if task in ("manifest","fit","all"):
        if LOCK.exists() and task!="manifest":
            raise RuntimeError("Predictions already sealed. Use verify or a fresh C1_RUN path.")
        stage("manifest",inputs)
    if task in ("all","fit"):
        stage("fourth_load",acquire)
        stage("predict_lock",predict)
        write("C1_timing_fit.csv",phases)
        phases=[]
    if task in ("all","verify"):
        from c1_score import score
        stage("offline",score)
        write("C1_timing_score.csv",phases)
        phases=[]
    if task in ("all","verify","plots"):
        from c1_plot import draw
        stage("figure",draw)
        write("C1_timing_plot.csv",phases)

if __name__=="__main__":
    main()
