"""Exploratory second-order test on two saved pulse-TM fits of the same ellipse data."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import eigh, lu_factor, lu_solve, solve
from scipy.optimize import minimize
from coarse import Coarse
from audit_continuous_shapes import sharp_moments

LIMIT = 6.5
LAYOUT = 'ellipse_TM_n24_pulse_pulse'
OBS = 'bp2_20261202_ellipse_TM_pw18x36_train12x24_noise05'


class PhysicalObjective:
    """Exact squared relative complex residual divided by two. All parameters real."""

    def __init__(self, model, y):
        self.g = model._dense_green
        self.s = model.S
        self.b = model.B
        self.y = y
        self.norm2 = np.vdot(y, y).real
        self.evaluations = self.hessian_evaluations = 0

    def evaluate(self, m, *, curvature=False):
        self.evaluations += 1
        a = np.eye(len(m)) - m[:, None] * self.g
        lu = lu_factor(a, check_finite=False)
        p = lu_solve(lu, m[:, None] * self.b, check_finite=False)
        u = self.b + self.g @ p
        r = self.s @ p - self.y
        value = .5 * np.vdot(r, r).real / self.norm2
        dual = lu_solve(lu, self.s.conj().T @ r, trans=2, check_finite=False)
        grad = np.real(np.sum(dual.conj() * u, axis=1)) / self.norm2
        if not curvature:
            return value, grad
        self.hessian_evaluations += 1
        # T and W apply only transposes, since these are complex analytic field derivatives.
        t = lu_solve(lu, self.s.T, trans=1, check_finite=False).T
        w = lu_solve(lu, self.g.T, trans=1, check_finite=False).T
        j = np.einsum('ri,it->rti', t, u).reshape(-1, len(m))
        gn = np.real(j.conj().T @ j) / self.norm2
        term = w * (t.T @ r.conj() @ u.T)
        hessian = gn + np.real(term + term.T) / self.norm2
        return value, grad, .5 * (hessian+hessian.T)


def inspect(obj, m, prefix, arrays):
    value, grad, h = obj.evaluate(m, curvature=True)
    low = m <= 1e-10
    high = m >= LIMIT-1e-10
    free = ~(low | high)
    multipliers = np.r_[grad[low], -grad[high]]
    pg = m - np.clip(m - grad, 0., LIMIT)
    vals, vecs = eigh(h[np.ix_(free,free)], check_finite=False)
    amin = np.zeros_like(m)
    amin[free] = vecs[:,0]
    # Directional centered gradient differences at the same analytic objective.
    rng = np.random.default_rng(261203)
    basis = [amin, rng.normal(size=m.shape), rng.normal(size=m.shape)]
    checks = []
    for v in basis:
        v = v / np.linalg.norm(v)
        v_true = h @ v
        row = {}
        for step in (3e-4, 3e-5, 3e-6):
            gp = obj.evaluate(m+step*v)[1]
            gm = obj.evaluate(m-step*v)[1]
            error = np.linalg.norm((gp-gm)/(2*step) - v_true)
            row[str(step)] = dict(absolute=float(error), relative=float(error/max(np.linalg.norm(v_true),1e-300)))
        checks.append(row)
    # Enlarging the face by all numerically weak active coordinates gives a
    # superset of its critical cone. This is a conservative curvature check.
    weak_at_bound = (low & (grad<=1e-9)) | (high & (-grad<=1e-9))
    extended = free | weak_at_bound
    ev_ext = eigh(h[np.ix_(extended,extended)], eigvals_only=True, check_finite=False)
    arrays.update({prefix+'_m':m, prefix+'_grad':grad, prefix+'_free_eigenvalues':vals,
                   prefix+'_min_free_eigenvector':amin, prefix+'_critical_superset_eigenvalues':ev_ext})
    return dict(relative_residual=float(np.sqrt(2*value)),objective=float(value),
                n_lower=int(low.sum()),n_upper=int(high.sum()),n_free=int(free.sum()),
                projected_gradient_l2=float(np.linalg.norm(pg)), projected_gradient_max=float(max(abs(pg))),
                max_free_grad=float(max(abs(grad[free]))), min_active_multiplier=float(multipliers.min()),
                weak_active_at_1e_9=int(weak_at_bound.sum()), min_free_eigenvalue=float(vals[0]),
                max_free_eigenvalue=float(vals[-1]), negative_free_eigenvalues=int((vals < -1e-11).sum()),
                min_extended_face_eigenvalue=float(ev_ext[0]),
                min_free_distance_to_box=float(np.min(np.minimum(m[free],LIMIT-m[free]))),
                hessian_directional_gradient_differences=checks)


def newton_refine(obj,m):
    history=[]
    for it in range(36):
        value, g, h = obj.evaluate(m,curvature=True)
        pg=np.linalg.norm(m-np.clip(m-g,0.,LIMIT))
        history.append(dict(iteration=it,objective=float(value),projected_gradient=float(pg)))
        if pg<3e-13:
            break
        fixed=((m<1e-10)&(g>0))|((m>LIMIT-1e-10)&(g<0))
        free=~fixed
        vals,vecs=eigh(h[np.ix_(free,free)],check_finite=False)
        if vals[0] <= 0:
            # Safeguard the Newton step. The actual eigenvalue is always reported.
            used=np.maximum(vals, max(vals[-1]*1e-7,1e-10))
        else:
            used=vals
        step=np.zeros_like(m)
        step[free]=-vecs @ ((vecs.T@g[free])/used)
        taken=False
        for half in range(22):
            trial=np.clip(m+step*2.**-half,0.,LIMIT)
            d=trial-m
            if np.max(abs(d))<1e-15 or (d@g)>=0:
                continue
            ftrial,gtrial=obj.evaluate(trial)
            pgn=np.linalg.norm(trial-np.clip(trial-gtrial,0.,LIMIT))
            if ftrial<=value+1e-4*(d@g) or (ftrial<=value+2e-16 and pgn<.9*pg):
                m=trial
                taken=True
                break
        history[-1].update(min_h=float(vals[0]),line_search_accepted=taken)
        if not taken:
            break
    return m,history


def box_step(g,h,lower,upper):
    """Primal active-set solve of a convex, trust-limited quadratic model."""
    x=np.zeros_like(g)
    active=np.where((lower==0)&(g>0),-1,np.where((upper==0)&(g<0),1,0))
    for _ in range(4*len(g)+12):
        q=g+h@x
        free=active==0
        d=np.zeros_like(x)
        if np.any(free):
            d[free]=solve(h[np.ix_(free,free)],-q[free],assume_a='pos',check_finite=False)
        if np.max(abs(d),initial=0)<1e-10 or q@d>=-1e-25:
            multipliers=np.where(active==-1,q,np.where(active==1,-q,np.inf))
            worst=np.argmin(multipliers)
            if multipliers[worst]>=-1e-13:
                break
            active[worst]=0
            continue
        hit=np.full_like(x,np.inf)
        up=d>1e-16
        dn=d < -1e-16
        hit[up]=(upper[up]-x[up])/d[up]
        hit[dn]=(lower[dn]-x[dn])/d[dn]
        ix=np.argmin(hit)
        scale=max(0.,min(1.,hit[ix]))
        x=np.clip(x+scale*d,lower,upper)
        if hit[ix] < 1-1e-12:
            active[ix]=1 if up[ix] else -1
            x[ix]=upper[ix] if up[ix] else lower[ix]
    return x


def constrained_newton(obj,m):
    history=[]
    trust=.3
    for it in range(220):
        f,g,h=obj.evaluate(m,curvature=True)
        norm=float(np.linalg.norm(m-np.clip(m-g,0.,LIMIT)))
        history.append(dict(iteration=it,objective=float(f),projected_gradient=norm))
        if norm<1e-13:
            break
        use=~(((m<=1e-12)&(g>0))|((m>=LIMIT-1e-12)&(g<0)))
        trial_h=h[np.ix_(use,use)]
        vals=eigh(trial_h,eigvals_only=True,check_finite=False)
        if vals[0]<1e-10:
            trial_h.flat[::len(trial_h)+1]+=1e-9-vals[0]
        step=np.zeros_like(m)
        step[use]=box_step(g[use],trial_h,np.maximum(-m[use],-trust),np.minimum(LIMIT-m[use],trust))
        accepted=False
        for half in range(16):
            a=2.**-half
            trial=np.clip(m+a*step,0.,LIMIT)
            trial[trial<1e-13]=0.
            trial[trial>LIMIT-1e-13]=LIMIT
            fv,gv=obj.evaluate(trial)
            if fv < f+1e-4*(g@(trial-m)) or (fv<=f+2e-17 and np.linalg.norm(trial-np.clip(trial-gv,0.,LIMIT))<.8*norm):
                m=trial
                accepted=True
                trust=min(.75,trust*1.4) if half==0 else max(.001,trust*.7)
                break
        history[-1].update(trust=trust,accepted=accepted)
        if not accepted:
            break
    return m,history


def physical_side_scores(out, arrays, summary):
    """Evaluate both refined fits on held-out ports and continuous material independently."""
    with np.load(out.parent/'offline'/f'{OBS}.npz') as data:
        full=Coarse('TM',24,2.,2*np.pi,data['theta'],data['rx_xy'],data['rx_pol'])
        truth=data['clean']
        held=np.ix_(data['rx_out'],data['tx_out'])
        fit=np.ix_(data['rx_train'],data['tx_train'])
        true_radius=np.linalg.norm(data['noise'])
    with np.load(out.parent/'obs'/f'{OBS}.npz') as training:
        noisy=training['y']
    mean,second=sharp_moments('ellipse',24)
    for tag in ('noisy_continue','noisy_projection'):
        rec=summary['records'][tag]
        for stage,stored in [('original','start'),('polished','polished')]:
            material=arrays[tag+'_'+stage+'_m']
            prediction=full.forward(material).y
            arrays[tag+'_'+stage+'_full_ports']=prediction
            rec[stored]['material_continuous_rel']=float(np.sqrt(np.sum(second-2*mean*material+material**2)/np.sum(second)))
            rec[stored]['injected_noise_ball_radius_ratio']=float(np.linalg.norm(prediction[fit]-noisy)/true_radius)
            rec[stored]['contrast_above_6_count']=int(np.count_nonzero(material>6))
            rec[stored]['double_holdout_rel']=float(np.linalg.norm((prediction-truth)[held])/np.linalg.norm(truth[held]))
        for key in ('material_continuous_rel','double_holdout_rel','injected_noise_ball_radius_ratio','contrast_above_6_count'):
            summary['compact'][tag][key]=rec['polished'][key]


def finish_controls(out,obj,summary,arrays):
    wall,cpu=perf_counter(),process_time()
    calls,curves=obj.evaluations,obj.hessian_evaluations
    compact={}
    for tag in ('noisy_continue','noisy_projection'):
        record=summary['records'][tag]
        if record['polished']['projected_gradient_l2']>1e-12:
            m,newlog=constrained_newton(obj,arrays[tag+'_polished_m'].copy())
            record['first_polish']=record['polished']
            record['box_quadratic_newton_history']=newlog
            record['polished']=inspect(obj,m,tag+'_polished',arrays)
        record['change_l2']=float(np.linalg.norm(arrays[tag+'_polished_m']-arrays[tag+'_original_m']))
        point=record['polished']
        compact[tag]={key:point[key] for key in (
            'relative_residual','projected_gradient_l2','max_free_grad','min_free_eigenvalue',
            'min_active_multiplier','n_lower','n_upper','n_free','weak_active_at_1e_9')}
        fds=[v['3e-05'] for v in point['hessian_directional_gradient_differences']]
        compact[tag]['fd_hv_absolute_max_at_3e_5']=max(v['absolute'] for v in fds)
        compact[tag]['fd_hv_relative_max_at_3e_5']=max(v['relative'] for v in fds)
    a,b=[arrays[tag+'_polished_m'] for tag in ('noisy_continue','noisy_projection')]
    t=np.linspace(0,1,65)
    segment=np.array([np.sqrt(2*obj.evaluate((1-x)*a+x*b)[0]) for x in t])
    arrays.update(segment_t=t,segment_train=segment)
    np.savez_compressed(out/'ellipse_basin_arrays.npz',**arrays)
    summary.update(segment_peak=float(max(segment)),segment_peak_t=float(t[np.argmax(segment)]),
                   segment_peak_above_worse=float(max(segment)-max(segment[0],segment[-1])),compact=compact)
    summary['exact_gradient_evaluations']+=obj.evaluations-calls
    summary['exact_hessian_evaluations']+=obj.hessian_evaluations-curves
    summary['cpu_seconds']+=process_time()-cpu
    summary['wall_seconds']+=perf_counter()-wall
    side_wall,side_cpu=perf_counter(),process_time()
    physical_side_scores(out,arrays,summary)
    np.savez_compressed(out/'ellipse_basin_arrays.npz',**arrays)
    summary['side_score_cpu_s']=process_time()-side_cpu
    summary['side_score_wall_s']=perf_counter()-side_wall
    (out/'ellipse_basin_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(compact,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--continue-saved',action='store_true',help='Continue a saved first refinement.')
    args=parser.parse_args()
    out=args.run/'review'
    with np.load(args.run/'obs'/f'{OBS}.npz') as f:
        op=Coarse('TM',24,float(f['side']),float(f['k']),f['theta'],f['rx_xy'],f['rx_pol'])
        obj=PhysicalObjective(op,f['y'])
    if args.continue_saved:
        summary=json.loads((out/'ellipse_basin_audit.json').read_text())
        with np.load(out/'ellipse_basin_arrays.npz') as saved:
            arrays={k:saved[k] for k in saved.files}
        finish_controls(out,obj,summary,arrays)
        return
    wall,cpu=perf_counter(),process_time()
    arrays={}
    records={}
    for tag in ('noisy_continue','noisy_projection'):
        with np.load(args.run/'scored'/LAYOUT/f'{tag}.npz') as f:
            start=f['m']
            start_raw_gap=float(np.max(abs(start-f['last_m'])))
        initial=inspect(obj,start,tag+'_original',arrays)
        result=minimize(obj.evaluate,start,jac=True,method='L-BFGS-B',bounds=[(0.,LIMIT)]*len(start),
                        options=dict(maxiter=950,maxls=25,maxcor=25,gtol=1e-11,ftol=5e-16))
        polished,history=newton_refine(obj,result.x.copy())
        final=inspect(obj,polished,tag+'_polished',arrays)
        records[tag]=dict(start=initial,selected_last_linf=start_raw_gap,
                          lbfgsb_iterations=int(result.nit),lbfgsb_termination=str(result.message),
                          after_lbfgsb_residual=float(np.sqrt(2*result.fun)),
                          newton_iterations=history,polished=final,
                          change_l2=float(np.linalg.norm(polished-start)))
        print(tag,final['relative_residual'],final['projected_gradient_l2'],
              final['min_free_eigenvalue'],final['min_active_multiplier'],flush=True)
    # The following sampled feasible line joins the actual second-order-audited endpoints.
    t=np.linspace(0,1,65)
    a,b=[arrays[tag+'_polished_m'] for tag in ('noisy_continue','noisy_projection')]
    segment=np.array([np.sqrt(2*obj.evaluate((1-x)*a+x*b)[0]) for x in t])
    arrays.update(segment_t=t,segment_train=segment)
    np.savez_compressed(out/'ellipse_basin_arrays.npz',**arrays)
    summary=dict(layout=LAYOUT,exploratory=True,target='half squared relative residual against frozen noisy train ports',
                 coordinates='real pixel values, Euclidean norm; active cutoff 1e-10, weak multiplier cutoff 1e-9',
                 condition='Numerical second-order check on the discrete box; no validated-interval certificate.',
                 records=records,segment_peak=float(segment.max()),segment_peak_t=float(t[np.argmax(segment)]),
                 segment_peak_above_worse=float(segment.max()-max(segment[0],segment[-1])),
                 exact_gradient_evaluations=obj.evaluations,exact_hessian_evaluations=obj.hessian_evaluations,
                 wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)
    finish_controls(out,obj,summary,arrays)


if __name__=='__main__':
    main()
