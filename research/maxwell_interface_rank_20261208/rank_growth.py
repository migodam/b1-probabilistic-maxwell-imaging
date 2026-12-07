"""Release physical modes only after a joint projected rank and prediction test."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import svd, svdvals

from vector_data import BASE, DESIGN_POS, EXTRA, POSITIONS, THIRD, jac_design


def admit(f, prediction, old, new, alpha=1., tau=2., fit_defect=0., hold_defect=0.):
    basis=f[:,old]
    extra=f[:,new]
    if len(old):
        u,s,_=svd(basis,full_matrices=False)
        u=u[:,s>np.max(s)*1e-12]
        extra=extra-u @ (u.T @ extra)
    novel=svdvals(extra)
    cols=np.r_[old,new].astype(int)
    _,s,v=svd(f[:,cols],full_matrices=False)
    if s[-1]<=np.max(s)*1e-12:
        return dict(accepted=False,independent_singular=novel.tolist(),sigma_min=float(s[-1]),gain=None)
    raw=[float(svdvals((h[:,cols] @ v.T)/s)[0]) for h in prediction]
    robust=[(g+hold_defect/s[-1])/(1-fit_defect/s[-1]) for g in raw] if s[-1]>fit_defect else None
    return dict(accepted=bool(s[-1]>=alpha and novel[-1]>=alpha and robust is not None and max(robust)<=tau),
                gain=raw,robust_gain=robust,sigma_min=float(s[-1]),independent_singular=novel.tolist())


def demo(out):
    # Same published developmental point in both acquisitions. Use physical parameter
    # scales before comparing the strength of different parameter directions.
    x=np.array([-.038,.026,.016,.158,7.1,.20,.044,-.027,.02,.015,.02,.03])
    physical=np.array([.07,.07,.07,.06,4.,.35]+[.12]*6)
    baseline=jac_design(x,BASE,POSITIONS)*physical
    candidates=[jac_design(x,f,DESIGN_POS)*physical for f in (BASE,THIRD)]
    rows={}
    for case,(freq,angles) in {'repeat':(BASE,POSITIONS),'new':EXTRA['upper']}.items():
        f=np.r_[baseline,jac_design(x,freq,angles)*physical]
        old=[]
        log=[]
        for propose in ([0,1,2,3,4,5],[6,7,8],[9,10],[11]):
            row=admit(f,candidates,old,propose)
            if row['accepted']:
                old.extend(propose)
            row['proposed']=propose
            row['active']=old.copy()
            log.append(row)
        rows[case]=log
    out.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    print({k:[(r['active'],r.get('gain')) for r in v] for k,v in rows.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    demo(p.parse_args().output)
