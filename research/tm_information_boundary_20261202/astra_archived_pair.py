"""Fit a changed weak inclusion to the *saved* reading with its exact clean-norm metadata."""
from pathlib import Path
from time import perf_counter,process_time
import sys
import numpy as np
from experiment_io import ARTIFACT,HERE,load_observation,save_arrays,save_record
from physics import TMOperator


def run():
    case='tm04__d1p0__a90__n25'
    obs=load_observation(ARTIFACT,case)
    out=HERE/'astra_stored_pair'
    with np.load(ARTIFACT/'truth'/'tm04__d1p0.npz') as truth:
        ix=np.flatnonzero(abs(truth['tx_angles'])<np.pi/4)
        y0=truth['Y_clean'][np.ix_(ix,ix)]
        m0=truth['m'].ravel(); strong=truth['strong'].ravel(); weak=truth['weak'].ravel()
        side=int(truth['side']); quad=str(truth['quadrature'])
    op=TMOperator(side,obs.width,obs.k,obs.tx,obs.rx,obs.radius_rx,obs.loss,
                  quadrature=quad,receiver_order=4,rtol=2e-10,dense_limit=0)
    # Strong-only block coefficients sample the same known coarse geometry in both equations.
    x,y=op.centers.T
    cuts=np.linspace(-.52,.52,6)
    labels=np.searchsorted(cuts[1:-1],x)+5*np.searchsorted(cuts[1:-1],y)
    block=[strong*(labels==j) for j in range(25) if np.sum(strong*(labels==j))>5]
    basis=np.stack(block,axis=1)
    rhs=obs.y
    clean_norm2=np.linalg.norm(y0)**2
    radius2=obs.noise_radius**2
    def evaluate(coeff,derivs=False):
        material=m0+.60*weak+basis@coeff
        state=op.state(material,need_rx=derivs)
        f=state.data
        r=f-rhs
        eq=np.array([np.vdot(f,f).real/clean_norm2-1,np.vdot(r,r).real/radius2-1])
        j=None
        if derivs:
            dfield=np.stack([op.jvp(state,q).ravel() for q in basis.T],axis=1)
            j=np.stack([2*(f.ravel().conj()@dfield).real/clean_norm2,2*(r.ravel().conj()@dfield).real/radius2])
        return eq,j,f,material
    coeff=np.zeros(basis.shape[1])
    cpu,wall=process_time(),perf_counter()
    rows=[]
    for i in range(25):
        e,j,f,m=evaluate(coeff,derivs=True)
        rows.append(dict(step=i,norm_e=float(np.linalg.norm(e)),clean=float(e[0]),noise=float(e[1]),
                         max_strong_perturb=float(np.max(abs(coeff)))))
        print(i,rows[-1],flush=True)
        if np.max(abs(e))<2e-10: break
        # Min-L2 gradient step toward both equalities. Keep each strong material in the box.
        d=np.linalg.lstsq(j,-e,rcond=1e-10)[0]
        factor=min(1.,.45/max(np.max(abs(d)),1e-300))
        for trial in range(12):
            alternative=np.clip(coeff+factor*d,-1.8,1.05)
            ee,_,_,_=evaluate(alternative)
            if np.linalg.norm(ee)<np.linalg.norm(e): break
            factor/=2
        else:
            break
        coeff=alternative
    eq,_,f,m=evaluate(coeff)
    save_arrays(out.with_suffix('.npz'),m0=m0.reshape(side,side),m1=m.reshape(side,side),
                base_clean=y0,alternate_clean=f,archived_y=rhs,noise=np.array(obs.noise_radius),
                coefficients=coeff,weak=weak.reshape(side,side),strong=strong.reshape(side,side))
    report=dict(obs_id=case,side=side,operator=quad,weak_shift=.60,strong_dof=coeff.size,
                weak_region_rms_gap=float(np.sqrt(np.dot(weak,(m-m0)**2)/weak.sum())),
                weak_region_mean_gap=float(np.dot(weak,m-m0)/weak.sum()),
                strong_region_rms_gap=float(np.sqrt(np.dot(strong,(m-m0)**2)/strong.sum())),
                full_l2_relative=float(np.linalg.norm(m-m0)/np.linalg.norm(m0)),
                clean_norm_ratio=float(np.linalg.norm(f)/np.linalg.norm(y0)),
                alt_residual_over_saved_radius=float(np.linalg.norm(f-rhs)/obs.noise_radius),
                base_residual_over_saved_radius=float(np.linalg.norm(y0-rhs)/obs.noise_radius),
                min_m=float(m.min()),max_m=float(m.max()),history=rows,counts=dict(op.counts),
                cpu=process_time()-cpu,wall=perf_counter()-wall)
    save_record(out.with_suffix('.json'),report)
    print(report,flush=True)
if __name__=='__main__':
    run()
