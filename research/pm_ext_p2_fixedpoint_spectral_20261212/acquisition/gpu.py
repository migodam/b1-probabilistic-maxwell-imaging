"""MPS fine-grid batch with a larger active-cell Krylov basis."""
import fine
from fine import *
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
import torch
from mps_physics import MPSFixture
torch.set_num_threads(1)

class ExtendedMPS(MPSFixture):
    def _mps_gmres(self, operator, diag, rhs, fields, norms):
        # The diagonal equals 1 outside contrast support. Restricting each
        # restart to that support is exact. Recover the exterior at the end.
        support=torch.nonzero((diag.flatten()-1).abs()>0).flatten()
        ncell=int(np.prod(rhs.shape[-3:]))
        ids=(support[None,:] + ncell*torch.arange(3,device="mps",dtype=torch.long)[:,None]).flatten()
        d=diag.expand(1,3,*rhs.shape[-3:]).reshape(1,-1).index_select(1,ids)
        restart=152 if self.freq < 3.6 else 228
        batch=max(1,min(len(rhs),11_000_000//(restart*len(ids))))
        self.ledger["restart_max"]=restart
        self.ledger["batch_cap"]=batch
        self.ledger["active_dim"]=len(ids)
        def take(v):
            return v.reshape(len(v),-1).index_select(1,ids)
        def put(v):
            z=torch.zeros((len(v),3*ncell),device="mps",dtype=v.dtype)
            z.index_copy_(1, ids, v)
            return z.reshape(len(v), *rhs.shape[1:])
        def act(v):
            return take(operator(put(v)))
        for start in range(0,len(rhs),batch):
            sl=slice(start,start+batch)
            b=take(rhs[sl])
            a=take(fields[sl])
            cols=len(b)
            best_res=np.inf
            for it in range(12):
                r=b-act(a)
                beta=self._norm(r)
                err=float((beta/norms[sl]).max())
                print("MPS",self.n,self.freq,start,it,"max_rel",err,flush=True)
                if err < 1.8e-6:
                    break
                if not np.isfinite(err) or err>50:
                    a=b*d
                    continue
                best_res=min(best_res,err)
                k=restart if err>1.e-4 else min(restart,96)
                storage=torch.empty((cols,k+1,len(ids)),device="mps",dtype=torch.complex64)
                storage_h=torch.empty_like(storage)
                h=torch.zeros((cols,k+1,k),device="mps",dtype=torch.complex64)
                storage[:,0]=r/beta[:,None].clamp_min(1e-30)
                storage_h[:,0]=storage[:,0].conj()
                for j in range(k):
                    self.ledger["batched_gmres_steps"]+=1
                    w=act(storage[:,j]*d).unsqueeze(-1)
                    V=storage[:,:j+1]
                    VH=storage_h[:,:j+1]
                    h1=VH@w
                    w=w-(h1.transpose(1,2)@V).transpose(1,2)
                    h2=VH@w
                    w=w-(h2.transpose(1,2)@V).transpose(1,2)
                    h[:,:j+1,j]=(h1+h2)[:,:,0]
                    length=self._norm(w)
                    h[:,j+1,j]=length
                    storage[:,j+1]=w[:,:,0]/length[:,None].clamp_min(1e-30)
                    storage_h[:,j+1]=storage[:,j+1].conj()
                h_cpu=h.cpu().numpy().astype(np.complex128)
                b_cpu=beta.cpu().numpy()
                coords=np.empty((cols,k),dtype=np.complex64)
                for i in range(cols):
                    goal=np.zeros(k+1,complex)
                    goal[0]=b_cpu[i]
                    coords[i]=np.linalg.lstsq(h_cpu[i],goal,rcond=1e-8)[0]
                a+=((self._tensor(coords)[:,None] @ storage[:,:-1])[:,0])*d
                del V,VH,storage,storage_h,h
            extend=put(a)
            ans=rhs[sl]+extend-operator(extend)
            ans.reshape(cols,-1).index_copy_(1,ids,a)
            fields[sl]=ans
        return fields

    def _cpu_original(self,x,source,fields,matched):
        err=super()._cpu_original(x,source,fields,matched)
        print("independent CPU c128",self.n,self.freq,"relative residual max",float(err.max()),flush=True)
        if not np.isfinite(err).all() or err.max()>3.e-6:
            raise ArithmeticError(f"GPU rejected by CPU audit {err.max()}")
        return err

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("n",type=int,choices=[24,32])
    parser.add_argument("parent",choices=PARENTS)
    parser.add_argument("frequencies",nargs="+",type=float,choices=FREQUENCIES)
    parser.add_argument("--dest",type=Path,default=OUTPUT)
    parser.add_argument("--source",type=Path,default=INPUT)
    args=parser.parse_args()
    run=args.dest if args.n==24 else args.dest/"ref32"
    if not (run/"legal/design.npz").exists():
        run=prepare(args.source,args.dest,args.n)
    fine.CheckedFixture=ExtendedMPS
    print("torch",torch.__version__,torch.backends.mps.is_available(),flush=True)
    for freq in args.frequencies:
        try:
            solve_one(run,args.n,args.parent,freq)
        except ArithmeticError as e:
            print("Rejected",args.n,args.parent,freq,str(e),flush=True)
        torch.mps.empty_cache()
    if all((run/"checkpoints"/f"{args.parent}_high_{f:.2f}.npz").exists() for f in FREQUENCIES):
        generate(run,args.n,args.parent)
