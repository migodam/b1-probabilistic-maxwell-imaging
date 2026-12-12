"""Blind estimator for an opaque array. No test identity, file paths or scoring signals."""
import os
for flag in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[flag] = "1"
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time
import sys
HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]/".artifacts"/HERE.name/"a"
os.environ["MPLCONFIGDIR"] = str(WORK/"mpl")
sys.path.insert(0,str(HERE.parent/"port_maxwell_full_audit_remediation_20261211"))
import b_regime3_run as parent
from b_regime3_run import F, SIGMA, np, Local, band_gls, _embed, external_loads, HOLD, STATES
from branch_study import loads_at, get_ideal, fit_chart
from calibration import _pack
from a_model import vf, mode_metrics

F_GHZ = F / 1e9
METHODS = ("local","band","v1","minimal","robust")


@lru_cache(maxsize=2)
def setup(n):
    characterized = parent.board(n)
    known = loads_at(characterized,np.broadcast_to(np.eye(n),(len(F),n,n)))
    ideal = get_ideal(known)
    board = np.stack([characterized[s] for s in ("off","series","series_witness")],axis=1)
    return known, ideal, board


@lru_cache(maxsize=1024)
def ab(n,k,key):
    # Pure cache key: n, frequency index, byte-identical five anchors + B at this bin.
    known, ideal, board = setup(n)
    arrays = np.frombuffer(key,dtype=np.complex128).reshape(6,n,n)
    chart, audit = fit_chart(known[k],arrays[:5],ideal[k])
    loc = Local(chart,board[k],np.stack((arrays[-1],arrays[-1])))
    _, _, roots = loc.roots(mixed=F[k] >= 3.3e9)
    predicted = np.stack([loc.wave(u.u)[1] for u in roots])
    return chart, roots, predicted, (audit["success"] and audit["locally_identifiable"])


@lru_cache(maxsize=1024)
def abc(n,k,key,c_key):
    chart, roots, pred, success = ab(n,k,key)
    known, _, board = setup(n)
    B = np.frombuffer(key,dtype=np.complex128).reshape(6,n,n)[-1]
    C = np.frombuffer(c_key,dtype=np.complex128).reshape(n,n)
    solver = Local(chart,board[k],np.stack((B,C)))
    wi, _, score, _ = solver.witness(roots, known[k], SIGMA)
    y, W, competing, sse = solver.refined(roots,known[k],SIGMA,covariance_reference=roots[wi].u)
    L = np.linalg.qr(W @ solver.rj(y)[1],mode="r")
    return solver, y, W, L, score, sse, success, competing, pred, roots, wi


def raw_score(front, Y):
    r = np.stack([W@_pack((loc.wave(u)-loc.waves)[...,*loc.upper])
                 for (loc,_,W,*_),u in zip(front,Y,strict=True)])
    return float(np.sum(r*r))


def x_predict(front, u, n):
    """Predict the three known extra loading challenges without their wave data."""
    known = setup(n)[0]
    result = []
    for name, added in external_loads(F,n).items():
        state = STATES.index(HOLD[name])
        a = []
        for k, (loc,*_) in enumerate(front):
            base = tuple(block[0] for block in loc.blocks)
            effective = _embed(base, u[k]+added[k])-_embed(base,u[k])
            a.append(loc.chart.apply(effective+known[k,state]))
        result.append(a)
    return np.array(result)


def criterion(poles,c,n,scale):
    modes=mode_metrics(poles,c,n,scale)
    for info in modes:
        center=info["center"]
        sharp=.45<=center<=4.05 and (info["q"]>80 or info["damping"]<.0125)
        info["reject"] = bool(info["q"]>400 or info["hnorm"]<2.5e-4 or
                              (sharp and info["hnorm"]<.005))
    return modes


def fit(front,valid,need_v1=True):
    """P8-v1 VFs and V2 lower-complexity model selection use the same candidate table."""
    start = perf_counter()
    chosen = [row for k,row in enumerate(front) if valid[k]]
    n = front[0][1].shape[0]
    y = np.array([r[1] for r in chosen])
    scale = float(np.median(np.linalg.norm(y,axis=(1,2))))
    y = y[:,*np.triu_indices(n)]
    R = np.array([r[3] for r in chosen])
    s = 1j*F_GHZ[valid]
    N = R.shape[0]*2*R.shape[1]
    local_sse = float(sum(row[5] for row in chosen))
    pool, rows = [], []
    def trial(order, seed=None):
        t0 = perf_counter()
        row = dict(index=len(rows), order=order, failure="", pruned=seed is not None)
        try:
            if seed is None:
                poles, steps, refl = vf.relocate(s,y,order)
                row.update(vf_steps=steps, reflected=refl)
            else:
                poles = seed
            poles, c, T, status = vf.refine(s,y,R,poles)
            row.update(status)
            if not np.all(poles.real<0):
                raise ArithmeticError("unstable")
            final, stats = vf.repair(poles,c,n,T)
            row.update(stats)
            pred = vf.matrices(vf.basis(s,poles)@final,n)
            raw = raw_score(chosen,pred)
            k = c.size+order
            row.update(sse=raw,k=k,aicc=raw+2*k+2*k*(k+1)/(N-k-1),
                       bic=raw+k*np.log(N))
            if not np.isfinite(raw) or not stats["certified"]:
                raise ArithmeticError("numerical or PR certificate failed")
            modes = criterion(poles,final,n,scale)
            row.update(modes=modes,admitted=not any(m["reject"] for m in modes))
            pool.append((row,poles,final,c))
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as err:
            row["failure"] = str(err)
        row["wall_s"] = perf_counter()-t0
        rows.append(row)

    def take(metric):
        return min((p for p in pool if metric=="aicc" or p[0]["admitted"]),
                   key=lambda p:p[0][metric],default=None)
    for order in range(9):
        trial(order)
    initial = take("aicc")
    v1_expand = initial is None or initial[0]["sse"] > 2*N
    if v1_expand:
        for order in range(9,17):
            trial(order)
    v1 = take("aicc")
    p8_pool = list(pool)
    v1_time = perf_counter()-start
    def too_large(entry):
        return entry is None or entry[0]["sse"]-local_sse > .68*N
    if not v1_expand and too_large(take("bic")):
        for order in range(9,17):
            trial(order)
    if too_large(take("bic")) and local_sse < .8*N:
        for order in range(17,21):
            trial(order)
    # Refit the first AICc candidate after removing all weak or unsupported
    # groups. Compete against the full set of directly fitted lower orders.
    top=take("aicc")
    if top is not None and not top[0]["admitted"]:
        keep=[p for p,m in zip(top[1],top[0]["modes"],strict=True) if not m["reject"]]
        r=sum(1+int(p.imag!=0) for p in keep)
        if r:
            trial(r,np.asarray(keep))
    best=take("bic")
    if best is None:
        raise ArithmeticError("no feasible V2 model")
    if need_v1 and v1 is None:
        raise ArithmeticError("no feasible V1 model")
    out = dict(minimal=best)
    if need_v1:
        # Two same-bank ablations separate the selection penalty and HSV/Q screen.
        bic_only = min(p8_pool,key=lambda x:x[0]["bic"])
        hsv_only = min((p for p in p8_pool if p[0]["admitted"]),
                       key=lambda x:x[0]["aicc"],default=None)
        if hsv_only is None:
            raise ArithmeticError("no screened v1 candidate")
        out.update(v1=v1,bic_only=bic_only,hsv_only=hsv_only)
    return out,dict(N=N,local_sse=local_sse,scale=scale,expanded=v1_expand,
                    v1_wall_s=v1_time,wall_s=perf_counter()-start,
                    candidates=rows,selected={k:p[0]["index"] for k,p in out.items()})


def register(raw,front,keys):
    """Test the C readout against A/B roots. Only fitted waves enter the tests."""
    n = raw.shape[-1]
    C = raw[-1]
    def loss(shift):
        sample=[]
        for k in range(1,len(F)-1):
            pred=front[k][8]
            value=np.linalg.norm(pred-C[k-shift],axis=(1,2)).min()
            sample.append(value/max(np.linalg.norm(C[k-shift]),1e-12))
        return float(np.median(sample))
    scores={b:loss(b) for b in [-1,0,1]}
    shift = min(scores,key=scores.get)
    if scores[shift]>.4*scores[0]:
        shift=0
    phase=np.zeros(len(F))
    dropped=np.zeros(len(F),dtype=bool)
    adjusted=list(front)
    threshold=120.
    for k,row in enumerate(front):
        if not 0<=k-shift<len(F):
            dropped[k]=True
            continue
        c=C[k-shift]
        if shift:
            row=abc(n,k,keys[k],c.tobytes())
        if row[4]>threshold:
            # P4's signed phase jumps. Accept a correction only when it also
            # passes the independent witness test. Drop a remaining outlier.
            pred=row[8]
            angles=[np.pi/12,-np.pi/12]
            angles.extend(np.angle(np.vdot(pc,c)) for pc in pred)
            loss_order=sorted(angles,key=lambda a:np.linalg.norm(
                pred-c*np.exp(-1j*a),axis=(1,2)).min())
            for a in loss_order:
                proposal=abc(n,k,keys[k],(c*np.exp(-1j*a)).tobytes())
                if proposal[4]<=threshold:
                    phase[k]=a
                    row=proposal
                    break
            if row[4]>threshold:
                dropped[k]=True
        adjusted[k]=row
    return adjusted,shift,scores,phase,dropped


def solve(wave):
    start,cpu=perf_counter(),process_time()
    raw=np.ascontiguousarray(wave,dtype=np.complex128)
    n=raw.shape[-1]
    assert raw.shape==(8,141,n,n) and n in (2,4)
    initial=[func.cache_info() for func in [setup,ab,abc]]
    setup(n)
    times=dict(setup_s=perf_counter()-start)
    arr=dict(n=n,frequency_hz=F)
    t=perf_counter()
    keys=[raw[[0,1,2,3,4,6],k].tobytes() for k in range(len(F))]
    front=[abc(n,k,keys[k],raw[-1,k].tobytes()) for k in range(len(F))]
    times["local_s"]=perf_counter()-t
    arr.update(local_q=np.stack([x[1] for x in front]),
               witness_sse=np.array([x[4] for x in front]),
               ab_roots=np.array([len(x[9]) for x in front]),
               abc_competing=np.array([x[7] for x in front]),
               chart_ok=np.array([x[6] for x in front]))
    t=perf_counter()
    try:
        band,steps,reason=band_gls([x[0] for x in front],arr["local_q"],[x[2] for x in front])
        arr["band_q"]=band
    except (ArithmeticError,ValueError,np.linalg.LinAlgError) as exc:
        arr["band_q"]=np.full_like(arr["local_q"],np.nan)
        steps,reason=-1,str(exc)
    times["band_extra_s"]=perf_counter()-t
    fits,diag=fit(front,np.ones(len(F),bool))
    t=perf_counter()
    restored,shift,scores,phase,dropped=register(raw,front,keys)
    times["registration_s"]=perf_counter()-t
    arr.update(phase_rad=phase,shift_bins=shift,dropped=dropped)
    if shift or np.any(phase) or np.any(dropped):
        if dropped.sum()>len(F)//3:
            raise ArithmeticError("insufficient registered bins")
        robust,diag_robust=fit(restored,~dropped,need_v1=False)
        fits["robust"]=robust["minimal"]
    else:
        fits["robust"]=fits["minimal"]
        diag_robust=None
    t=perf_counter()
    for method,(r,p,c,pre) in fits.items():
        arr[method+"_poles"]=p
        arr[method+"_coeff"]=c
        arr[method+"_pre_coeff"]=pre
        arr[method+"_order"]=r["order"]
        arr[method+"_q"]=vf.matrices(vf.basis(1j*F_GHZ,p)@c,n)
    for method in METHODS:
        arr[method+"_x"]=x_predict(front,arr[method+"_q"],n)
    times.update(predict_s=perf_counter()-t,wall_s=perf_counter()-start,cpu_s=process_time()-cpu)
    cache = {}
    for func,before in zip([setup,ab,abc],initial,strict=True):
        after=func.cache_info()
        cache[func.__name__]=dict(hits=after.hits-before.hits,misses=after.misses-before.misses)
    details=dict(cache=cache,time=times,fit=diag,robust_fit=diag_robust,shift=shift,shift_loss=scores,
                 dropped_bins=np.flatnonzero(dropped).tolist(),rephased_bins=np.flatnonzero(phase).tolist(),
                 band_steps=steps,band_stop=reason)
    return arr,details
