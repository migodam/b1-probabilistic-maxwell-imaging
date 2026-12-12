"""Colab-only, paired 24^3 readout of fixed 12^3 materials. Never opens a vault."""
from pathlib import Path
import os, sys, time, platform, json
for var in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'port_maxwell_highres_3d_benchmark_20261211'))
from contract import TARGETS, FREQUENCIES, held_probe_response, coded
from physics import Fixture
from mps_physics import MPSFixture  # shared, independent double-precision CPU audit only
AX=(-3,-2,-1)
class CUDAFixture(Fixture):
    def __init__(self,f):
        super().__init__(24,f,fine=True,held=True)
        self._audit_kernel=None
        self.kernel=torch.as_tensor(self._kernel,dtype=torch.complex64,device='cuda')
    def green(self,fields):
        z=torch.fft.fftn(fields,s=(self.pad,)*3,dim=AX)
        t=torch.empty_like(z)
        for i,(u,v,w) in enumerate(((0,1,2),(1,3,4),(2,4,5))):
            t[:,i]=self.kernel[u]*z[:,0]+self.kernel[v]*z[:,1]+self.kernel[w]*z[:,2]
        self.ledger['cuda_rhs']+=len(fields)
        return torch.fft.ifftn(t,dim=AX)[...,:self.n,:self.n,:self.n].contiguous()

    @torch.inference_mode()
    def _field_solutions(self,x,source,initial,*,matched=False):
        assert not matched and initial is None
        self.ledger['forward_solve_rhs']+=len(source)
        rhs=torch.as_tensor(source,dtype=torch.complex64,device='cuda')
        chi=torch.as_tensor((self.alpha*x).reshape(self.shape),dtype=rhs.dtype,device=rhs.device)
        diag=1/(1-complex(self.self_term)*chi)
        def op(v):return v-self.green(v*chi)
        def dot(a,b):return (a.conj()*b).reshape(len(a),-1).sum(1)
        def norm(v):return torch.linalg.vector_norm(v.reshape(len(v),-1),dim=1)
        def div(a,b):return a/torch.where(abs(b)>1e-30,b,torch.ones_like(b))
        def col(t):return t.reshape(-1,1,1,1,1)
        field=rhs*diag
        tol=4.e-7*norm(rhs)
        # Restart from an explicit field residual to control cancellation.
        for cycle in range(2):
            r=rhs-op(field)
            active=norm(r)>tol
            if not active.any().item():break
            shadow=r.clone()
            p=torch.zeros_like(r)
            v=torch.zeros_like(r)
            rho=alpha=omega=rhs.new_ones(len(rhs))
            for j in range(48):
                if j%4==0 and not active.any().item():break
                new=dot(shadow,r)
                beta=div(new,rho)*div(alpha,omega)
                p=r+col(beta)*(p-col(omega)*v)
                ph=p*diag
                v=op(ph)
                alpha=div(new,dot(shadow,v))
                field+=torch.where(col(active),col(alpha)*ph,0.)
                s=r-col(alpha)*v
                active=active & (norm(s)>tol)
                sh=s*diag
                u=op(sh)
                omega=div(dot(u,s),dot(u,u))
                field+=torch.where(col(active),col(omega)*sh,0.)
                r=torch.where(col(active),s-col(omega)*u,0.)
                active=active & (norm(r)>tol)
                rho=new
        fields=field.cpu().numpy()
        # Same original-equation verification as the parent Apple GPU code.
        err=MPSFixture._cpu_original(self,x,source,fields,False)
        bad=np.flatnonzero(~np.isfinite(err)|(err>3e-6))
        if len(bad):
            self.ledger['cpu_fallback_rhs']+=len(bad)
            fields[bad],_=super()._field_solutions(x,source[bad],None)
            err=MPSFixture._cpu_original(self,x,source,fields,False)
        return fields,err

def main():
    if not torch.cuda.is_available():raise RuntimeError('Select a T4 or L4 runtime')
    gpu=torch.cuda.get_device_name()
    if not any(key in gpu for key in ['T4','L4']):raise RuntimeError('Expected T4 or L4')
    torch.set_num_threads(1)
    tic=time.perf_counter()
    with np.load(HERE/'fine_input.npz',allow_pickle=False) as data:
        gamma=data['gamma']
        snr=70 if f'{TARGETS[0]}_70_A' in data.files else 80
        keys=[f'{name}_{snr}_{arm}' for name in TARGETS for arm in ('C','A','B')]
        assert set(data.files)==set(keys+['gamma'])
        x={k:np.kron(data[k],np.ones((2,)*3)).ravel() for k in keys}
    results={}; audit=[]
    for i,f in enumerate(FREQUENCIES):
        m=CUDAFixture(f)
        for key in keys:
            start=time.perf_counter()
            s,_,cache,err=m.evaluate(x[key])
            assert np.isfinite(s).all() and np.isfinite(err) and err<=1e-5
            wave=held_probe_response(s,gamma[i]) if i<4 else coded(s[:16,:16],gamma[i])
            results[key+'_'+str(i)]=wave
            results[key+'_res_'+str(i)]=np.array(cache['residuals'])
            audit.append(dict(key=key,ghz=f,error=err,s=time.perf_counter()-start))
            del cache
        print('frequency',f,'done. CPU fallback RHS',m.ledger['cpu_fallback_rhs'],flush=True)
        results['ledger_'+str(i)]=np.array(json.dumps(dict(m.ledger),default=float))
        del m
    assert len(audit)==90
    meta=dict(gpu=gpu,system=platform.platform(),torch=str(torch.__version__),s=time.perf_counter()-tic,
              cuda_peak_bytes=torch.cuda.max_memory_allocated(),audit=audit,complete=True)
    p=HERE/'fine_sealed.npz'
    with p.with_suffix('.part').open('wb') as out:np.savez_compressed(out,meta=json.dumps(meta),**results)
    p.with_suffix('.part').replace(p)
    print('P5COMPLETED',gpu,meta['s'],max(r['error'] for r in audit))
if __name__=='__main__':main()
