"""Isolated, post hoc 7250 MHz algebra check. No selection and no test target labels."""
from contract import np, HERE, OUT, ONLINE, Calibration, OriginalState, perf_counter
from fresnel_dbim import FresnelPorts, load_online
from cie3d import _ReceiverSubspace, fresnel_cie_block
from fit import power
import json
import csv


def diagnostic():
    """First SOM step at air in float32 and via an independent left-Gram step in float64."""
    start = perf_counter()
    case = "target-03"
    cal = Calibration.load(ONLINE/"calibration.json")
    f = 7250
    g = cal.geometry(24,.16)
    keys,obs,_ = load_online(ONLINE,case,cal)
    use = keys[:,0]==f
    backend = OriginalState(f,g)
    def build(dtype):
        ports = FresnelPorts(g,keys[use],np,dtype)
        return fresnel_cie_block(ports,obs[use],cal.by_frequency[f],backend.auxiliary,None)
    b = build(np.complex64)
    rec = _ReceiverSubspace(b,np,np.complex64,.1)
    jd = rec.dpcs()
    wd = (1/power(rec.data)).astype(np.float32)
    ws = (1/power(b.incident)).astype(np.float32)
    d = np.where(rec.mask,rec.apply(jd)-rec.data,0)
    direction = -rec.project(rec.adjoint(d*wd)+jd*ws)
    dj = rec.project(direction)
    dd = np.where(rec.mask,rec.apply(dj),0)
    den = wd*power(dd)+ws*power(dj)
    num = np.sum((direction.conj()*direction).real,axis=0,dtype=np.float64)
    alpha = np.divide(num,den,out=np.zeros_like(num),where=den>0).astype(np.float32)
    j32 = jd+dj*alpha
    defect = j32-jd
    err32 = power(defect-rec.project(defect))
    del direction,dj,defect
    full = build(np.complex128)
    H = full.receiver
    gram = H@H.conj().T
    j64 = np.zeros_like(full.incident)
    ref = np.zeros_like(j64)
    rows = []
    for i in range(j64.shape[1]):
        sel = np.flatnonzero(full.mask[:,i])
        h = H[sel]
        y = full.observed[sel,i]
        lam,U = np.linalg.eigh(gram[np.ix_(sel,sel)])
        lock = lam>.01*lam[-1]
        coeff = U.conj().T@y
        ref[:,i] = h.conj().T@(U[:,lock]@(coeff[lock]/lam[lock]))
        a = coeff[~lock]
        weak = lam[~lock]
        if len(weak) and np.linalg.norm(a)>0:
            p_coeff = a/np.vdot(y,y).real
            p2 = (weak*abs(p_coeff)**2).sum()
            curvature = (weak**2*abs(p_coeff)**2).sum()/np.vdot(y,y).real + p2/np.vdot(
                full.incident[:,i],full.incident[:,i]).real
            delta_j = (h.conj().T@(U[:,~lock]@p_coeff))*(p2/curvature)
        else:
            # A full row-rank retained block leaves a stationary first step.
            delta_j = np.zeros_like(ref[:,i])
        j64[:,i] = ref[:,i]+delta_j
        lock_def = np.linalg.norm((U[:,lock].conj().T@(h@delta_j))/np.sqrt(lam[lock]))
        mask = np.unique(keys[use,1:3],axis=0)[i]
        rows.append(dict(tx_az=int(mask[0]),tx_polar=int(mask[1]),rows=len(sel),dominant32=int(rec.ranks[i]),
                         dominant64=int(lock.sum()),alpha32=float(alpha[i]),
                         leakage32_sq=float(err32[i]),leakage64_sq=float(lock_def**2),
                         delta_first32_64_sq=float(np.linalg.norm(j32[:,i]-j64[:,i])**2)))
    # Same physical G, contrasting the two auxiliary currents and reading this tone alone.
    def scalar(j):
        q = full.incident + full.green(j.astype(np.complex128))
        num = ((q.conj()*j).real).reshape(-1,3,len(rows)).sum((1,2))
        den = (abs(q)**2).reshape(-1,3,len(rows)).sum((1,2))
        return np.clip(num/den,0,7)
    x32 = scalar(j32)
    x64 = scalar(j64)
    peak = max(rows,key=lambda r:r["leakage32_sq"])
    result = dict(case=case,MHz=f,lock32=float(np.sqrt(err32.sum()/power(jd).sum())),
                  lock64=float(np.sqrt(sum(r["leakage64_sq"] for r in rows)/power(ref).sum())),
                  rank_changes=sum(r["dominant32"]!=r["dominant64"] for r in rows),
                  complete_dominant=sum(r["dominant64"]==r["rows"] for r in rows),
                  largest_leak=peak,largest_leak_share=peak["leakage32_sq"]/err32.sum(),
                  current_relative=float(np.linalg.norm(j32-j64)/np.linalg.norm(j64)),
                  tone_only_material_relative=float(np.linalg.norm(x32-x64)/np.linalg.norm(x64)),
                  tone_only_max_chi32=float(x32.max()),tone_only_max_chi64=float(x64.max()),
                  elapsed=perf_counter()-start)
    dest = HERE/"evidence"
    dest.mkdir(exist_ok=True)
    (dest/"first_step_check.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    with (dest/"first_step_sources.csv").open("w",newline="") as stream:
        w = csv.DictWriter(stream,fieldnames=tuple(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(result)


if __name__=="__main__":
    diagnostic()
