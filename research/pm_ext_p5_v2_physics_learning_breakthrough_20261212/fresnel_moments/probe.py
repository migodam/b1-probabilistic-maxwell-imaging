"""Offline scalar Fourier probes of proposal deltas. No instrument or measurements."""
from itertools import product
import numpy as np
from polybox import rows
from moment_audit import packet

DIRECTIONS=np.array([p for p in product((-1,0,1),repeat=3)
                     if any(p) and next(v for v in p if v)!=-1],dtype=float)
assert DIRECTIONS.shape==(13,3)
DIRECTIONS/=np.linalg.norm(DIRECTIONS,axis=1)[:,None]
LENGTHS=np.array([0.,1/16,1/8,1/4,1/2,1.,2*np.pi*8.e9*.08/299792458.])
PHASE=LENGTHS[:,None,None]*(DIRECTIONS@rows(24)[1:4])[None,:,:]
EXP=np.exp(1j*PHASE)
POLY=1+1j*PHASE-.5*PHASE**2
BOUND=np.abs(PHASE)**3/6


def series(z,x):
    v=(x-z).ravel()/max(1.,float(z.sum()))
    shape=PHASE.shape[:2]
    def transform(kernel,w):
        return (kernel.reshape(-1,len(v))@w).reshape(shape)
    value=transform(EXP,v)
    lower=transform(POLY,v)
    third=transform(BOUND,np.abs(v))
    remainder=abs(value-lower)
    assert np.max(remainder-third)<=2.e-13
    def rms(a):return float(np.sqrt(np.mean(abs(a)**2)))
    for j,k in enumerate(LENGTHS):
        yield dict(kappa=k,n_directions=13,response_rms=rms(value[j]),response_max=abs(value[j]).max(),
            quadratic_rms=rms(lower[j]),remainder_rms=rms(remainder[j]),bound_rms=rms(third[j]),
            worst_absolute_excess=(remainder[j]-third[j]).max())


def run(work,out):
    from compare import LABEL,csvrows,export
    ids={v:k for k,v in LABEL.items()}
    table=[]
    for item in csvrows(out/"moments.csv"):
        info={k:item[k] for k in ("instance","target","arm","source","accepted","accepted_step")}
        q=packet(work/item["instance"]/ids[item["target"]]/item["arm"]/item["source"])
        if "filtered" in q:q["clipped"]=np.clip(q["filtered"],0.,7.)
        for name in ("fraction","projected","filtered","clipped","trial"):
            if name not in q:continue
            table.extend(dict(**info,stage=name,**r) for r in series(q["z"],q[name]))
    export(out/"plane_probe.csv",table)
    return dict(probe_rows=len(table),probe_worst_excess=max(q["worst_absolute_excess"] for q in table))
