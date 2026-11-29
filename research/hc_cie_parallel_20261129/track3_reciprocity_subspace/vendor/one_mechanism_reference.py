"""Paired mechanism experiment on unchanged SRAP archived observations.

Uses the repository's Green FFT, material readout and physical objective.
The reciprocal arm changes only a fixed current projector relative to its
released-current control. It reads no material labels while solving.
"""
from __future__ import annotations
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import sys, json, time, argparse
from collections import Counter
import numpy as np
from scipy import linalg as la
from scipy.fft import fftn, ifftn

ROOT=Path(__file__).resolve().parents[1]
REPO=Path(os.environ.get('HC_CIE_REPO',ROOT/'repo'))
sys.path[:0]=[str(REPO),str(REPO/'research/srap_cie_array_study_20261121'),
             str(ROOT/'route_b')]
import legacy_la
from reciprocity import ReciprocityProjector
from research.research_max_struct_r6.src.fft_tsom_ops import NativeFourierAPCS
from research.research_max_struct_r2.src.cie_global import _baseline_readout


class FourierSpan:
    """Orthogonal span of Fourier modes plus receiver/source columns.

    All additional columns are fixed by the array. Both paired arms use
    exactly this same space; the reciprocity projector leaves it invariant.
    """
    def __init__(self,shape,mf,V,B,include_source=True):
        self.shape=shape
        axes=[np.unique(np.r_[np.arange(mf),np.arange(n-mf,n)]) for n in shape]
        self.mask=np.zeros(shape,bool);self.mask[np.ix_(*axes)]=True
        Z=np.column_stack((V,B.conj())) if include_source else V.copy()
        scale=max(la.norm(Z,2),1.)
        Z-=self.fourier(Z)
        U,s,_=la.svd(Z,full_matrices=False,check_finite=False)
        threshold=1e-11*scale
        self.U=U[:,s>threshold]
        self.rank=int(self.mask.sum()+self.U.shape[1])

    def fourier(self,J):
        a=fftn(J.reshape(self.shape+(-1,)),axes=(0,1),norm='ortho')
        a[~self.mask]=0
        return ifftn(a,axes=(0,1),norm='ortho').reshape(J.shape)

    def __call__(self,J):
        return self.fourier(J)+self.U@(self.U.conj().T@J)


def public_path(case_id):
    base=ROOT/'source_arrays'
    p=base/'legacy_inputs/.runs/public'/f'{case_id}.npz'
    return p if p.is_file() else base/'data/public'/f'{case_id}.npz'


def load(case_id):
    with np.load(public_path(case_id),allow_pickle=False) as z:
        d={k:z[k] for k in z.files}
    c=json.loads(str(d['case_json']))
    c.setdefault('side',int(round(np.sqrt(d['E'].shape[0]))))
    return d,c


def run(case_id,arm,iterations=500,outdir=None,initial='zero',rank_rtol=None):
    public,case=load(case_id)
    outdir=Path(outdir or ROOT/'experiment/results');outdir.mkdir(parents=True,exist_ok=True)
    fn=outdir/f'{case_id}__{arm}__{initial}.npz'
    if fn.exists():return {'cached':str(fn)}
    t0=time.perf_counter();c0=time.process_time()
    model=legacy_la.PaperModel(public,case,legacy_la.Clock(1e8))
    B,Y,S=model.E,public['Y'],public['S'];n,ns=B.shape
    if model.ports.mask is not None:raise ValueError('This experiment needs common receivers.')
    U,s,Vh=la.svd(S,full_matrices=False,check_finite=False)
    rank=min(15,len(s)) if rank_rtol is None else int(np.sum(s>=rank_rtol*s[0]))
    V=Vh[:rank].conj().T
    JD=V@((U[:,:rank].conj().T@Y)/s[:rank,None])
    rec=ReciprocityProjector(B)
    released=arm.startswith('released')
    reciprocal='reciprocal' in arm
    sourcewise=arm.endswith('sourcewise')
    if reciprocal and sourcewise:raise ValueError('Reciprocity requires common scalar steps.')
    orth_hard=arm=='orthogonal_hard_dual_global'
    wd=1/np.maximum(np.sum(abs(Y)**2,axis=0),1e-300)
    ws=1/np.maximum(np.sum(abs(B)**2,axis=0),1e-300)
    reg=lambda m:model.reg.evaluate(m)[:2]
    cfg={'cache_material_value_gradient':True}
    lo=np.zeros(n);hi=np.full(n,20.)
    m=np.zeros(n)
    if initial=='homogeneous':m[:]=.5
    elif initial=='born':
        m,_=_baseline_readout(JD,B,m,None,ws,1.,(lo,hi),reg,True,cfg,model.clock.counts)
    elif initial!='zero':raise ValueError(initial)
    mats=[];currents=[];trace=[];checks=[]
    step=0;old_coeff={};J=JD.copy()
    def audit(stage,delta2):
        val,res,pred=model.objective(m,Y)
        state=J-m[:,None]*(B+model.green.apply(J))
        rpart=J-rec(J)
        trace.append(dict(step=step,stage=stage,physical_objective=val,
            physical_residual=res,wall=time.perf_counter()-t0,cpu=time.process_time()-c0,
            current_state_relative=la.norm(state)/max(la.norm(J),1e-300),
            reciprocity_distance=la.norm(rpart)/max(la.norm(J),1e-300),delta2=delta2))
        mats.append(m.copy());currents.append(J.copy())
    audit(-1,None)
    for stage,(mf,bm) in enumerate(zip((5,7,10),(6.,2.,.5))):
        bj=6.
        if released:
            span=FourierSpan(model.shape,mf,V,B,include_source='nosource' not in arm)
            project=(lambda j:rec(span(j))) if reciprocal else span
            J=project(J)
            err=la.norm(project(J)-J)/max(la.norm(J),1e-300)
            checks.append(dict(stage=stage,span_rank=span.rank,
                subspace_idempotence=err,contains_incident_conjugates=la.norm(span(B.conj())-B.conj())/la.norm(B)))
        elif orth_hard:
            basis=NativeFourierAPCS(model.shape,mf,V,model.clock.counts)
            basis_matrix=basis.apply(np.eye(basis.k,dtype=complex))
            left,vals,_=la.svd(basis_matrix,full_matrices=False,check_finite=False)
            left=left[:,vals>1e-11*vals[0]]
            project=lambda j:left@(left.conj().T@j)
            J=JD+project(J-JD)
            checks.append(dict(stage=stage,span_rank=left.shape[1],orthogonal_hard=True))
        else:
            basis=NativeFourierAPCS(model.shape,mf,V,model.clock.counts)
            frequencies=[tuple(map(int,f)) for f in basis.frequencies]
            A=np.array([old_coeff.get(f,np.zeros(ns,complex)) for f in frequencies])
            J=JD+basis.apply(A)
        Q=B+model.green.apply(J)
        old_g=old_d=None
        for it in range(iterations):
            p=(bj/(1+bj*m))[:,None]
            D=S@J-Y;R=p*(J-m[:,None]*Q)
            v=p*(R*ws)
            raw=S.conj().T@(D*wd)+v-model.green.adjoint(m[:,None]*v)
            g=project(raw) if released or orth_hard else basis.adjoint(raw)
            axis=0 if sourcewise else None
            d=-g
            if old_g is not None:
                pr=np.maximum(0.,np.sum((g.conj()*(g-old_g)).real,axis=axis)/
                              np.maximum(np.sum(abs(old_g)**2,axis=axis),1e-300))
                d+=old_d*pr
                bad=np.sum((g.conj()*d).real,axis=axis)>=0
                if axis is None:
                    if bad:d=-g
                else:d[:,bad]=-g[:,bad]
            dJ=d if released or orth_hard else basis.apply(d)
            dQ=model.green.apply(dJ);dd=S@dJ;dr=p*(dJ-m[:,None]*dQ)
            den=wd*np.sum(abs(dd)**2,axis=0)+ws*np.sum(abs(dr)**2,axis=0)
            if axis is None:den=np.sum(den)
            alpha=-np.sum((g.conj()*d).real,axis=axis)/np.maximum(den,1e-300)
            change=d*alpha
            ref=J if released or orth_hard else A
            delta2=float(np.sum(abs(change)**2)/max(np.sum(abs(ref)**2),1e-300))
            J+=dJ*alpha;Q+=dQ*alpha
            if not (released or orth_hard):A+=change
            m,_=_baseline_readout(J,Q,m,bm,ws,1.,(lo,hi),reg,True,cfg,model.clock.counts)
            old_g,old_d=g,d;step+=1
            if (it+1)%50==0 or it==iterations-1:audit(stage,delta2)
        if not (released or orth_hard):old_coeff={f:a.copy() for f,a in zip(frequencies,A)}
    best=int(np.argmin([x['physical_objective'] for x in trace]))
    receipt=dict(case=case_id,arm=arm,initial=initial,iterations_per_stage=iterations,
        rank=rank,rank_rtol=rank_rtol,receiver_singular_values=s.tolist(),
        winner_checkpoint=best,checks=checks,trace=trace,counts=dict(model.clock.counts),
        elapsed_wall=time.perf_counter()-t0,elapsed_cpu=time.process_time()-c0,
        protocol='same original input; fixed work; no truth during inversion; candidate=min physical objective')
    np.savez_compressed(fn,material=mats[best],current=currents[best],
        material_final=m,mats=np.array(mats),currents=np.array(currents),
        receipt=np.array(json.dumps(receipt)))
    fn.with_suffix('.json').write_text(json.dumps(receipt,indent=2))
    return {k:receipt[k] for k in ('case','arm','initial','winner_checkpoint','elapsed_wall','elapsed_cpu')}|{'chosen':trace[best]}


def score(outdir=None):
    outdir=Path(outdir or ROOT/'experiment/results')
    rows=[]
    for fn in sorted(outdir.glob('*.npz')):
        with np.load(fn,allow_pickle=False) as z:
            rec=json.loads(str(z['receipt']));m=z['material'];mf=z['material_final'];J=z['current']
        public,c=load(rec['case'])
        if rec['case'].startswith('la'):
            truth=legacy_la.material(c,public['centers'])
        else:
            with np.load(ROOT/'source_arrays/data/truth'/f"{rec['case']}.npz") as z:
                truth=z['m'] if 'm' in z else z['truth']
        fg=truth>.5*truth.max();bg=~fg
        def metrics(m):
            pred=m>.5*truth.max()
            support=truth>.1*truth.max()
            air=truth<=1e-12*truth.max()
            return dict(L2=float(la.norm(m-truth)/la.norm(truth)),
                IoU=float(np.sum(pred&fg)/max(np.sum(pred|fg),1)),
                inside_relative=float(la.norm((m-truth)[fg])/la.norm(truth[fg])),
                background_relative=float(la.norm(m[bg])/la.norm(truth)),peak=float(m.max()),
                foreground_relative=float(la.norm((m-truth)[support])/la.norm(truth[support])),
                true_air_leakage_relative=float(la.norm(m[air])/la.norm(truth)))
        rows.append(dict(case=rec['case'],arm=rec['arm'],initial=rec['initial'],
            wall=rec['elapsed_wall'],cpu=rec['elapsed_cpu'],rank=rec['rank'],
            metric_definitions={'IoU':'strict half-peak truth threshold',
                'inside_relative':'truth > 0.5 max(truth)',
                'background_relative':'legacy diagnostic: norm of m below half-peak; not pure air for multi-material truth',
                'foreground_relative':'truth > 0.1 max(truth), local truth norm denominator',
                'true_air_leakage_relative':'truth <= 1e-12 max(truth), full truth norm denominator'},
            **metrics(m),final=metrics(mf),chosen=rec['trace'][rec['winner_checkpoint']]))
    (outdir/'scores.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(rows,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cases',default='la180_austria_rot0_eps3p5')
    p.add_argument('--arms',default='native_dual_sourcewise,native_dual_global,released_dual_global,released_reciprocal_dual_global')
    p.add_argument('--iterations',type=int,default=500);p.add_argument('--outdir')
    p.add_argument('--initial',default='zero');p.add_argument('--rank-rtol',type=float)
    p.add_argument('--score',action='store_true');a=p.parse_args()
    if a.score:score(a.outdir)
    else:
        for case in a.cases.split(','):
            for arm in a.arms.split(','):
                print(json.dumps(run(case,arm,a.iterations,a.outdir,a.initial,a.rank_rtol)),flush=True)
