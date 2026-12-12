"""Offline finite-section spectrum. No accessor from reconstructions to this file."""
from pathlib import Path
from time import perf_counter,process_time
import os,sys,csv,argparse
for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy import linalg as la
from scipy.sparse.linalg import eigs, ArpackNoConvergence
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'port_maxwell_highres_3d_benchmark_20261211'))
from physics import Fixture
from contract import TARGETS,FIT_FREQS
from scipy.fft import fftn
EXTRA=('eccentric_core_shell_high','hollow_cube_high')
OUT=HERE/'results'/'spectra3d'
OUT.mkdir(parents=True,exist_ok=True)

def matrices(fix,xyz):
    """Gather the exact cropped stencil (component major), verify by a padded FFT."""
    ii=np.flatnonzero(xyz.ravel()>0)
    point=np.array(np.unravel_index(ii,xyz.shape)).T
    ds=np.moveaxis((point[:,None]-point[None,:])%fix.pad,-1,0)
    elems=fix._stencil[(slice(None),)+tuple(ds)]
    g=np.block([[elems[j] for j in row] for row in [[0,1,2],[1,3,4],[2,4,5]]]).astype(complex)
    ix=(ii[None,:]+np.arange(3)[:,None]*xyz.size).ravel()
    b=fix._B128_t[:,ix].T.copy()
    rng=np.random.default_rng(710)
    v=rng.standard_normal(len(ix))+1j*rng.standard_normal(len(ix))
    whole=np.zeros(3*xyz.size,complex)
    whole[ix]=v
    ref=fix._apply_green(whole.reshape((1,3)+xyz.shape),
                         kernel=fftn(fix._stencil.astype(complex),axes=(-3,-2,-1))).ravel()[ix]
    check=la.norm(g@v-ref)/la.norm(ref)
    assert check<2e-12 and la.norm(g-g.T)<1e-7*la.norm(g)
    return np.tile(xyz.ravel()[ii],3),g,b,check

def measure(a,prefix,full,row,archive):
    if full:
        vals=la.eigvals(a,check_finite=False,overwrite_a=True)
        row[prefix+'_method']='dense'
    else:
        rng=np.random.default_rng(185)
        vals=[]
        for j in range(2):
            v0=rng.standard_normal(len(a))+1j*rng.standard_normal(len(a))
            try:
                eig,vec=eigs(a,k=3,ncv=48,which='LM',tol=2e-10,v0=v0,maxiter=55)
            except ArpackNoConvergence:
                return measure(a,prefix,True,row,archive)
            d=np.argmax(abs(eig))
            row[prefix+'_res'+str(j)]=la.norm(a@vec[:,d]-eig[d]*vec[:,d])
            vals.append(eig[d])
        row[prefix+'_spread']=abs(abs(vals[0])-abs(vals[1]))
        if row[prefix+'_spread']>2e-7 or max(row[prefix+'_res'+str(j)] for j in range(2))>1e-7:
            return measure(a,prefix,True,row,archive)
        row[prefix+'_method']='Arnoldi2'
        vals=np.array(vals)
    archive[prefix]=vals
    row[prefix]=float(abs(vals).max())
    if prefix=='pr':
        row['dr']=float(abs(.5*(1+vals)).max())

def single(path,case,freq,load):
    dest=OUT/f'{case}_{freq:.1f}_{load}.csv'
    if dest.exists():return
    start=perf_counter()
    t0=process_time()
    fix=Fixture(12,freq)
    with np.load(path/'vault'/f'{case}.npz') as f:
        x,g0,b,check=matrices(fix,f['x_projected'])
    u=load*fix._P
    c=fix.port_factor*b.T
    g=g0-b@u@c
    n=len(x)
    rows=dict(case=case,freq=freq,reference=('matched' if load else 'open'),n=n,
              stencil_fft_rel=check,update_fro=la.norm(g-g0)/la.norm(g0))
    arc={}
    ident=np.eye(n)
    alpha=fix.alpha
    xc=x*alpha
    # Check exact undoing of a 16-column loaded representation.
    jo=la.solve(ident-xc[:,None]*g0,xc[:,None]*b,check_finite=False)
    jv=la.solve(ident-xc[:,None]*g,xc[:,None]*b,check_finite=False)
    recon=jv@la.inv(np.eye(16)-u@c@jv)
    rows['undo_rel']=la.norm(recon-jo)/la.norm(jo)
    rows['rel_true_vie']=la.norm(recon-xc[:,None]*(b+g0@recon))/la.norm(xc[:,None]*b)
    assert rows['rel_true_vie']<1e-9
    # Full spectra at 3 GHz. Other rows use two independent starts, escalate on disagreement.
    main=freq==3.
    for beta in [0,6,1]:
        mat=(x/(1+beta*x))[:,None]*(alpha*g+beta*ident)
        measure(mat,'cie'+str(beta) if beta else 'born',main,rows,arc)
    if main:
        rows['norm_G']=la.svdvals(g,check_finite=False)[0]
        rows['min_im']=la.eigvalsh((g-g.T.conj())/(2j),subset_by_index=(0,0),check_finite=False)[0]
        gamma=1.
        s=(1+1j*gamma*xc)/(1-1j*gamma*xc)
        w=ident-2j*gamma*la.inv(g+1j*gamma*ident,check_finite=False)
        measure(s[:,None]*w,'pr',True,rows,arc)
    rows.update(cpu_s=process_time()-t0,wall_s=perf_counter()-start)
    np.savez_compressed(dest.with_suffix('.npz'),**arc)
    with dest.open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows));writer.writeheader();writer.writerow(rows)
    print(case,freq,load,{k:round(rows[k],6) for k in ('born','cie6','cie1','pr','dr','min_im','wall_s') if k in rows},flush=True)

def combine():
    items=[]
    for path in sorted(OUT.glob('*.csv')):
        with path.open() as fp:
            items+=list(csv.DictReader(fp))
    if items:
        names=dict.fromkeys(k for r in items for k in r)
        with (HERE/'results'/'spectrum3d.csv').open('w',newline='') as fp:
            wr=csv.DictWriter(fp,fieldnames=names);wr.writeheader();wr.writerows(items)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts',type=Path,default=ROOT/'.artifacts'/HERE.name/'acquisition')
    p.add_argument('--cases',nargs='+',default=(*TARGETS,*EXTRA))
    p.add_argument('--combine-only',action='store_true')
    opt=p.parse_args()
    if not opt.combine_only:
        for case in opt.cases:
            for f in ([3.,2.4,3.6,4.2] if case in EXTRA else [3.]):
                for load in (0,1):single(opt.artifacts,case,f,load)
    combine()
