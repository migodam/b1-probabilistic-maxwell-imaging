"""Interval certificate of a finite-box strict local minimum for the saved binary discrete TM operator."""
from __future__ import annotations
import argparse
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
from flint import acb,arb,acb_mat,ctx
import flint
from experiment_io import ARTIFACT,HERE,load_observation,save_arrays,save_record
from specimens import render


def ball(mat):
    return acb_mat([[acb(float(z.real),float(z.imag)) for z in row] for row in mat])


def capture(p):
    case='tm01__d2p5__a360__n10'
    obs=load_observation(ARTIFACT,case);op=obs.op()
    with np.load(HERE/'baseline_results/main'/case/'dbim.npz') as z:
        m=z['selected_m']
    active=np.flatnonzero(m)
    witness=render('tm01',op.side).m.ravel()
    other=np.flatnonzero(witness)
    save_arrays(p,material=m,active=active,ga=op._green_block(np.arange(op.n),active),
                incident=op.E,receiver=op.S,Y=obs.y,loss=np.array(op.loss),
                feasible_index=other,feasible_values=witness[other],feasible_green=op._green_block(other,other))


def run(inputs,capture_new=False):
    if capture_new or not inputs.exists():
        capture(inputs)
    wall,cpu=perf_counter(),process_time()
    ctx.prec=128;ctx.threads=1
    with np.load(inputs) as z:
        m,a = z['material'],z['active']
        source,receiver,y = z['incident'],z['receiver'],z['Y']
        ga=z['ga']
        loss=acb(1,float(z['loss']))
        wi,wm,wg=z['feasible_index'],z['feasible_values'],z['feasible_green']
    if not np.all((m==0)|(m==3)) or len(a)!=4:
        raise ValueError('Certificate expects the sealed four-upper-bound box vertex')
    # With frozen binary G as exact data, only the four active cells need inversion.
    A=ball(ga[a])
    c=acb_mat([[loss*int(m[p]) if i==j else 0 for j in range(len(a))] for i,p in enumerate(a)])
    ident=acb_mat([[int(i==j) for j in range(len(a))] for i in range(len(a))])
    inv=(ident-A*c).inv()
    ga=ball(ga)
    ea=ball(source[a])
    sa=ball(receiver[:,a])
    total=ball(source)+ga*(c*inv*ea)
    effective=ball(receiver)+(sa*c*inv)*ga.transpose()
    observed=ball(y)
    residual=(sa*c*inv*ea).transpose()-observed
    # g[p]=Re{loss times sum_{tr} conj(residual_tr)*total_pt*effective_rp}/||Y||^2.
    source_side=total*residual.conjugate()
    norm=sum((v.real*v.real+v.imag*v.imag for row in observed.tolist() for v in row),arb(0))
    margins=[]
    for i in range(len(m)):
        derivative=(loss*sum((source_side[i,j]*effective[j,i] for j in range(receiver.shape[0])),acb(0))).real/norm
        margins.append(derivative if m[i]==0 else -derivative)
    # Written rational constants are intentionally rounded outward and checked in interval arithmetic.
    lower_gate=arb(12)/10000
    upper_gate=arb(32)/10000
    strict=all(g>lower_gate and g<upper_gate for g in margins)
    if not strict:
        raise ArithmeticError('Insufficient certified margin for the claimed vertex')
    def squared(matrix):
        return sum((v.real*v.real+v.imag*v.imag for row in matrix.tolist() for v in row),arb(0))
    # Certify that another box material has a lower objective on the same binary model.
    # Only the nonzero columns of this competitor are needed on its own support.
    assert np.all((wm>=0)&(wm<=3))
    wc=[loss*acb(float(v)) for v in wm]
    wa=ball(wg)
    wa=acb_mat([[int(i==j)-wa[i,j]*wc[j] for j in range(len(wi))] for i in range(len(wi))])
    wt=wa.solve(ball(source[wi]))
    wc_t=acb_mat([[wc[i]*wt[i,j] for j in range(source.shape[1])] for i in range(len(wi))])
    competitor=(ball(receiver[:,wi])*wc_t).transpose()-observed
    phi=squared(residual)/(2*norm);psi=squared(competitor)/(2*norm)
    if not (phi>arb(4)/10 and psi<arb(1)/100):
        raise ArithmeticError('Second feasible material not proven better at declared thresholds')
    result=dict(verified=True,strict_boundary_objective=str(phi),feasible_competitor_objective=str(psi),
                feasible_competitor_active=len(wi),case='tm01__d2p5__a360__n10',python_flint=flint.__version__,
                precision_bits=ctx.prec,zero_count=int(np.sum(m==0)),upper_count=int(np.sum(m==3)),
                inward_derivative_minimum_lower_exact='12/10000',inward_derivative_maximum_upper_exact='32/10000',
                smallest_ball=str(min(margins,key=float)),largest_ball=str(max(margins,key=float)),
                objective='0.5*||F(m)-Y||^2/||Y||^2',material_box=[0,3],
                qualification='Binary Green, illumination, receiver and measured-port matrices are exact inputs to this finite-dimensional certificate.',
                input_file=inputs.name,cpu=process_time()-cpu,wall=perf_counter()-wall)
    save_record(HERE/'astra_vertex_certificate.json',result)
    print(result,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=HERE/'astra_vertex_inputs.npz')
    p.add_argument('--capture',action='store_true')
    args=p.parse_args()
    run(args.inputs,args.capture)
