"""Independent pre-run analysis on public Austria operator and legal homogeneous material."""
from pathlib import Path
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[v] = '1'
import json
import sys
import time
import numpy as np
from scipy import linalg as la
from scipy.sparse.linalg import LinearOperator, eigsh

OUT = Path(__file__).resolve().parent
WS = OUT.parents[2]
sys.path.insert(0,str(WS/'research/srap_cie_array_study_20261121'))
import legacy_la

def top_sv(M):
    operator=LinearOperator(M.shape,matvec=lambda u:M.conj().T@(M@u),dtype=M.dtype)
    value=eigsh(operator,k=1,which='LA',return_eigenvectors=False,tol=1e-10,
                v0=np.ones(M.shape[1]))[0]
    return float(np.sqrt(value))

def pixel_test(rng):
    # The comparison grid is an independent upper bound on the true minimum.
    beta=3.25-2.75j
    largest_excess=0.
    n=256
    pts=np.linspace(0,20,8193)
    for _ in range(n):
        J=rng.normal(size=4)+1j*rng.normal(size=4)
        E=rng.normal(size=4)+1j*rng.normal(size=4)
        w=rng.uniform(.1,1.,4)
        A=np.sum(w*abs(E)**2); H=np.sum(w*(E.conj()*J).real); C=np.sum(w*abs(J)**2)
        def fun(x):
            return abs(beta)**2*(A*x*x-2*H*x+C)/abs(1+beta*x)**2
        aa=beta.real; cc=abs(beta)**2
        rs=np.roots([A*aa+H*cc,A-C*cc,-(H+C*aa)])
        candidates=[0.,20.]+[x.real for x in rs if abs(x.imag)<1e-12 and 0<x.real<20]
        winner=min(fun(np.asarray(candidates)))
        grid=min(fun(pts))
        largest_excess=max(largest_excess,float(winner-grid))
    return dict(pixels=n,grid_points=len(pts),maximum_objective_excess_over_grid=largest_excess)

def main():
    start=time.process_time()
    public=next((OUT/'inputs').glob('*/source_arrays/legacy_inputs/.runs/public/la180_austria_rot0_eps3p5.npz'))
    with np.load(public, allow_pickle=False) as z:
        c=json.loads(str(z['case_json']))
        model=legacy_la.PaperModel(z,c,legacy_la.Clock(1.e8))
        G=model.G
    n=len(G)
    eye=np.eye(n)
    # Austria receiver arrays carry no information about the sign of the outgoing kernel.
    # Use phi=1 throughout, independent of any truth or image fit.
    eig=la.eigvals(G,check_finite=False)
    imag=(G-G.conj().T)/(2j)
    he=la.eigvalsh(imag.real,check_finite=False)
    paths={}
    for key,beta in [('upper',3.25+2.75j),('lower',3.25-2.75j),('real',3.25)]:
        M=(beta*eye+G)/(1+beta)
        paths[key]=dict(radius=float(max(abs((beta+eig)/(1+beta)))),norm2=top_sv(M))
    # Reciprocal passive defective example. Its T has a stable spectrum and a transient amplification.
    s=.8
    ex=np.array([[s+1j*s,1j*s],[1j*s,-s+1j*s]])
    beta=.5
    T=(ex+beta*np.eye(2))/(1+beta)
    # Objective and projected gradient for conjugate complex beta at heterogeneous material.
    rng=np.random.default_rng(20261129)
    z=lambda shape:rng.normal(size=shape)+1j*rng.normal(size=shape)
    x=np.linspace(0,4,n)[:,None]; J=z((n,2)); E=model.E[:,:2]+G@J
    def pieces(beta):
        p=beta/(1+beta*x); f=p*(J-x*E)
        v=p.conj()*f
        return float(la.norm(f)**2),v-G.conj().T@(x*v)
    f1,g1=pieces(3.25+2.75j); f2,g2=pieces(3.25-2.75j)
    direction=z(J.shape)
    def energy(current):
        return .5*la.norm(((3.25-2.75j)/(1+(3.25-2.75j)*x))*
                          (current-x*(model.E[:,:2]+G@current)))**2
    deriv=np.vdot(g2,direction).real
    step=1e-4
    fd=(energy(J+step*direction)-energy(J-step*direction))/(2*step)
    mhet=np.array([.65,.25])
    v=np.array([.1,-.35])
    ghet=np.array([[-.7,.15],[.15,.7]])+1j*np.outer(v,v)
    het={}
    for name,eta in [('upper',3.25+2.75j),('lower',3.25-2.75j)]:
        M=(mhet/(1+eta*mhet))[:,None]*(ghet+eta*np.eye(2))
        het[name]=dict(radius=float(max(abs(la.eigvals(M)))),singular_values=la.svdvals(M).tolist())
    payload=dict(operator='public Austria 32x32 / EqualAreaGreen / homogeneous x=1',input_path=str(public.relative_to(OUT)),
      sign_probe='semicircle connecting 6 and .5, midpoint 3.25 +/- 2.75i (also midpoint real control)',
      imag_min=float(he[0]),imag_max=float(he[-1]),hermitian_imag_nonreal=float(la.norm(imag.imag)),paths=paths,
      passive_reciprocal_nonnormal=dict(s=s,beta=beta,radius=float(max(abs(la.eigvals(T)))),norm2=float(la.svdvals(T)[0]),
       passive_min=float(la.eigvalsh((ex-ex.conj().T)/(2j))[0])),
      conjugate_state_cost_rel=abs(f1-f2)/f1,conjugate_gradient_rel=float(la.norm(g1-g2)/la.norm(g1)),
      heterogeneous_passive_reciprocal=het, complex_current_derivative_relative=float(abs(fd-deriv)/max(1,abs(deriv))),
      bounded_pixel_diagnostic=pixel_test(rng),
      cpu_seconds=time.process_time()-start)
    output=OUT/'results/astra_spectral_preflight.json'
    output.write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(payload,indent=2))

if __name__=='__main__':
    main()
