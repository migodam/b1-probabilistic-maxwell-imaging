"""Post hoc all-64-bit field audit of two frozen hypotheses. No observed waves."""
from pathlib import Path
import sys,os,time,zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gpu import *
class Check(CUDAFixture):
    @torch.inference_mode()
    def _field_solutions(self,x,source,initial,*,matched=False):
        assert source is self._B and initial is None and not matched
        b=self.inc128
        chi=torch.as_tensor(x.reshape(self.shape)*self.alpha,device='cuda')
        diag=(1.-complex(self.self_term)*chi).reciprocal()
        assert b.dtype==chi.dtype==self.full.dtype==torch.complex128
        def op(u):return u-self.green(u*chi)
        def dot(u,v):return (u.conj()*v).flatten(1).sum(1)
        def norm(u):return torch.linalg.vector_norm(u.flatten(1),dim=1)
        def sc(d):return d.view(-1,1,1,1,1)
        def div(u,v):return u/torch.where(abs(v)>1.e-60,v,torch.ones_like(v))
        e=torch.zeros_like(b)
        scale=norm(b);tol=scale*2.e-11
        for cycle in range(6):
            r=b-op(e);shadow=r.clone()
            active=norm(r)>tol
            if not active.any().item():break
            v=torch.zeros_like(r);p=torch.zeros_like(r)
            alpha=omega=rho=b.new_ones(len(b))
            for step in range(100):
                if step%4==0 and not active.any().item():break
                rn=dot(shadow,r)
                p=r+sc(div(rn,rho)*div(alpha,omega))*(p-sc(omega)*v)
                ph=p*diag;v=op(ph)
                alpha=div(rn,dot(shadow,v))
                e+=torch.where(sc(active),sc(alpha)*ph,0.)
                s=r-sc(alpha)*v
                active=active&(norm(s)>tol)
                u=op(s*diag);omega=div(dot(u,s),dot(u,u))
                e+=torch.where(sc(active),sc(omega)*(s*diag),0.)
                r=torch.where(sc(active),s-sc(omega)*u,0.)
                active=active&(norm(r)>tol)
                rho=rn
        error=(norm(e-self.green(e*chi)-b)/scale).cpu().numpy()
        assert np.isfinite(error).all() and error.max()<=1.e-9,error.max()
        return e.cpu().numpy(),error
def solve(file,models,out):
    tick=clock()
    gamma=design()[0];waves={};detail=[]
    with np.load(file) as f:
        assert set(f.files)=={'a','b'}
        for side in ('a','b'):
            x=f[side].ravel();fit=[];hidden=[]
            for k,m in enumerate(models):
                start=clock()
                before=m.ledger['green_apply_rhs']
                s,_,_,err=m.evaluate(x)
                wave=coded(s[:16,:16],gamma[k])
                if k<4:
                    fit.append(wave);hidden.append(held_probe_response(s,gamma[k]))
                else:waves[side+'_h2']=wave
                detail.append(dict(side=side,freq=float(m.freq),seconds=clock()-start,
                    mvp=m.ledger['green_apply_rhs']-before,**m.last_audit))
            waves.update({side+'_fit':np.stack(fit),side+'_h1':np.stack(hidden)})
    write_npz(out/file.name,**waves)
    log=dict(rows=detail,elapsed=clock()-tick,device=torch.cuda.get_device_name())
    write_json(out/(file.stem+'.json'),log)
    print('closed',file.stem,round(log['elapsed'],5),flush=True)
if __name__=='__main__':
    tick=clock()
    models=[Check(24,f,fine=True,held=i<4) for i,f in enumerate(FREQUENCIES)]
    print('setup_s',clock()-tick,flush=True)
    out=Path('precise');out.mkdir(exist_ok=True)
    files=sorted(Path('testpair').glob('*.npz'),reverse=True)
    assert len(files)==24
    for p in files:
        if not (out/(p.stem+'.json')).exists():solve(p,models,out)
        with zipfile.ZipFile('results.part','w',zipfile.ZIP_STORED) as z:
            for q in sorted(out.glob('*')):
                if q.suffix in ('.npz','.json'):z.write(q,q.name)
        Path('results.part').replace('results.zip')
