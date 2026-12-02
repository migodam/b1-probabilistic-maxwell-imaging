"""DEV-only 2×2 relaxation intervention at fixed geometry, bath and conductivity."""
from __future__ import annotations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import lsq_linear

from contract import BATH, C0, F_HZ, RECEIVER_XY, SIDE, SOURCE_XY, columns, view
from fine_forward import FineTM, green
from generate import maps, specimen, spectrum


def model_error(q):
    out={}
    for name in ('flat','single','dual'):
        design=columns(name)
        data=np.r_[q.real,q.imag]
        arr=np.vstack((design.real,design.imag))
        coef=lsq_linear(arr,data,bounds=(0,np.inf),tol=1e-11).x
        out[name]=float(np.linalg.norm(design@coef-q)/np.linalg.norm(q))
    return out


def main(output):
    rng=np.random.default_rng(202612022)
    rng.integers(2**62,size=2)
    props=[specimen(rng,i,True) for i in range(4)][3]
    wall,shell,_,core=maps(props,96)
    sx,rx,_,_=view('half10')
    emit,sense=SOURCE_XY[sx], RECEIVER_XY[rx]
    bg=props['bath']
    distance=sense[:,None,:]-emit
    direct=np.stack([green(2*np.pi*f/C0*np.sqrt(e),distance)
                     -green(2*np.pi*f/C0*np.sqrt(BATH),distance)
                     for f,e in zip(F_HZ,bg,strict=True)])
    core_set=[]
    for who in ('host','core'):
        nominal=props[who].copy()
        one=nominal.copy()
        one[2]=125.
        core_set.append((nominal,one))
    provider=FineTM(96,SIDE,F_HZ,emit,sense,bg)
    results=[]
    for h,wall_params in enumerate(core_set[0]):
        sh=spectrum(wall_params)
        baseline=bg[:,None,None]*(1-shell)+sh[:,None,None]*shell
        baseline+=(sh-props['bath_einf'])[:,None,None]*(wall-shell)
        neg=provider.forward(baseline)+direct
        for w,core_params in enumerate(core_set[1]):
            wk=spectrum(core_params)
            eps=baseline+wk[:,None,None]*core
            pos=provider.forward(eps)+direct
            results.append((h,w,pos,neg,sh,wk,float(wall_params[2]),float(core_params[2])))
    orig=results[0]
    noise=.10*np.sqrt(np.mean(np.abs(orig[2])**2,axis=(1,2)))
    d=lambda a: float(np.linalg.norm(np.sqrt(2)*a/noise[:,None,None]))
    table=[]
    for h,w,pos,neg,sh,wk,t1,t2 in results:
        table.append({'wall_tau_replaced':bool(h),'core_tau_replaced':bool(w),
                      'wall_tau_ps':t1,'core_tau_ps':t2,
                      'removal_signed_d':d(pos-neg),
                      'full_field_difference_vs_original_d':d(pos-orig[2]),
                      'host_field_difference_vs_original_d':d(neg-orig[3]),
                      'removal_signature_change_vs_original_d':d((pos-neg)-(orig[2]-orig[3])),
                      'wall_spectral_relerror':model_error(sh-bg),
                      'core_spectral_relerror':model_error(wk)})
    output.write_text(json.dumps({'view':'half10','size':96,'only_changed':'tau in one or both tissues',
                                 'original_complex_sigma_by_frequency':noise.tolist(),
                                 'rows':table},indent=2)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))
