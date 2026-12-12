"""Offline diagnostic, no fit decisions. Original-kernel and end-point spectral checks."""
from physics import *
from evaluate import csvwrite,EVID
from scipy import linalg
from run import Restricted
from fixed_trace import probe
import argparse

def audit_one(t,b,idx,x):
    # Fixed seed. Check restriction against true full padded FFT and Fourier synthesis.
    row={}; rng=np.random.default_rng(120858)
    a=rng.standard_normal((3*K,2))+1j*rng.standard_normal((3*K,2))
    full=np.zeros((N**3,3,2),complex);full[idx]=a.reshape(K,3,2)
    ker=Kernel3(N,L,wave_number(b.f))
    fft=ker.apply(full).reshape(-1,3,2)[idx].reshape(3*K,2)
    row['green_fft_error']=float(norm(fft-b.g@a)/norm(fft))
    F=Restricted(idx,6)
    from cie3d import _Fourier
    f=_Fourier((N,N,N),6,np)
    result=f.decode(f.adjoint(full.reshape(3*N**3,2))).reshape(-1,3,2)[idx].reshape(3*K,2)
    row['fourier_gram_error']=float(norm(F.decode(F.adjoint(a))-result)/norm(result))
    # Compare current correction to an original solve. VIE entry layout is xyz per voxel.
    E=np.c_[b.e,(b.h/b.scale).T]
    J0,r0=exact(b.g,x,E)
    Jv,rv=exact(b.gv,x,np.c_[E,b.B])
    row['original_residual']=r0
    row['loaded_residual']=rv
    row['schur_unload_error']=float(norm(recover(b.B,Jv)-J0)/norm(J0))
    # Test fixed point defect directly at the exact loaded current.
    xc=x.repeat(3)[:,None]; e=np.c_[E,b.B]
    psi=(b.gv+1j*GAMMA*I)@Jv
    s=(1+1j*GAMMA*xc)/(1-1j*GAMMA*xc)
    row['cayley_fixed_error']=float(norm(psi-(s-1)*e-s*(b.U@psi))/norm(psi))
    row['cie_fixed_error']=float(norm(Jv-xc/(1+BETA*xc)*(e+(b.gv+BETA*I)@Jv))/norm(Jv))
    # Helmholtz tangent in the raw physical convention, before instrument conjugation.
    z=rng.normal(size=K)
    tau=1e-5
    P=[b.h@exact(b.g,x+tau*d*z,b.e)[0] for d in (-1,1)]
    T=E+b.g@J0; nt=b.e.shape[1]
    tangent=b.scale*(T[:,nt:].T@(z.repeat(3)[:,None]*T[:,:nt]))
    row['jvp_central_error']=float(norm(((P[1]-P[0])/(2*tau)-tangent)[b.mask])/norm(tangent[b.mask]))
    assert max(row.values())<1e-6,row
    return row

def single(t,loaded):
    tag=f'{t}_{"loaded" if loaded else "open"}'
    path=EVID/f'{tag}.json'; EVID.mkdir(exist_ok=True)
    tick=time.perf_counter(); cpu=time.process_time()
    with np.load(OUT/t/'DBIM/sealed.npz') as z:
        idx=z['idx']; x=z['chi'].ravel()[idx]
    with np.load(OUT/t/'input/7250.npz') as z: b=S(f=7250,**dict(z))
    shape(b,loaded);cayley(b)
    result=dict(target=t,reference='virtual' if loaded else 'open',f_MHz=b.f,active=K,
                peak_contrast=float(x.max()),rank=int(b.B.shape[1]))
    result.update(audit_one(t,b,idx,x))
    xc=x.repeat(3)[:,None]
    s=(1+1j*GAMMA*xc)/(1-1j*GAMMA*xc)
    eig={}
    for name,beta in (('Born',0.),('CIE6',6.),('CIE',BETA),('PR',None)):
        a=s*b.U if beta is None else xc/(1+beta*xc)*(b.gv+beta*I)
        eig[name]=linalg.eigvals(a,check_finite=False,overwrite_a=True)
    eig['DR']=(1+eig['PR'])/2
    for name,v in eig.items():result['rho_'+name]=float(abs(v).max())
    traces=[r for name in ('Born','CIE','CIE6','DR') for r in probe(b,x,name,result['reference'],t)]
    csvwrite(f'{tag}_trajectory.csv',traces)
    result.update(G_norm2=float(linalg.svdvals(b.gv)[0]),
                  min_Im_G=float(linalg.eigvalsh(b.gv.imag,subset_by_index=(0,0))[0]),
                  G_update_rank_bound=int(b.B.shape[1]),U_norm2=float(linalg.svdvals(b.U)[0]),
                  wall=time.perf_counter()-tick,cpu=time.process_time()-cpu)
    np.savez_compressed(EVID/f'{tag}_spectra.npz',**eig)
    dump(path,result);print(result,flush=True)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--targets',nargs='+',default=TARGETS,choices=TARGETS)
    a=p.parse_args()
    for t in a.targets:
        for loaded in (False,True):single(t,loaded)
    rows=[json.loads(path.read_text()) for t in TARGETS for label in ('open','loaded')
          for path in [EVID/f'{t}_{label}.json'] if path.is_file()]
    csvwrite('spectrum.csv',rows)
