"""Post-selection mixed-precision defect correction on the same discrete Green stencil.
Compare two passive perturbations, their reciprocal two-state identity and the stored Jd.
"""
from secants import *
def make(path):
    pack(path)
    with zipfile.ZipFile(path,'a',zipfile.ZIP_DEFLATED) as z:z.write(Path(__file__).resolve(),(D/'precision.py').relative_to(ROOT))
def norm(t):return float(np.linalg.norm(t))
def rel(t,u):return norm(t-u)/norm(u)
def compute():
    import torch
    sys.path.insert(0,str(H))
    from physics import Fixture
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    cpu=time.process_time();tick=time.perf_counter()
    m=Fixture(24,4.6,fine=True)
    print('reference',torch.cuda.get_device_name(),torch.__version__,flush=True)
    axes=(-3,-2,-1)
    def tensor(x,dt=torch.complex128):return torch.as_tensor(x,dtype=dt,device='cuda')
    full=torch.fft.fftn(tensor(m._stencil),dim=axes)
    narrow=full.to(torch.complex64)
    def green(a):
        f=torch.fft.fftn(a,s=(m.pad,)*3,dim=axes)
        y=torch.empty_like(f)
        k=full if a.dtype==torch.complex128 else narrow
        for i,(u,v,w) in enumerate([(0,1,2),(1,3,4),(2,4,5)]):
            y[:,i]=f[:,0]*k[u]+f[:,1]*k[v]+f[:,2]*k[w]
        return torch.fft.ifftn(y,dim=axes)[...,:24,:24,:24].contiguous()
    shape=(16,3,24,24,24)
    source=tensor(m._B128).reshape(shape)
    snorm=torch.linalg.vector_norm(source.reshape(16,-1),dim=1)
    order=24
    basis=torch.empty(16,order+1,3*24**3,dtype=torch.complex64,device='cuda')
    def state(x,initial):
        X=tensor(m.alpha*x.reshape((24,)*3))
        reduced=X.to(torch.complex64)
        P=(1-complex(m.self_term)*X).reciprocal()
        p=P.to(torch.complex64)
        f=source*P if initial is None else initial.clone()
        log=[]
        for it in range(41):
            rhs=source-f+green(X*f)
            mag=torch.linalg.vector_norm(rhs.view(16,-1),dim=1)
            err=float((mag/snorm).max())
            log.append(err)
            if err<3.e-11:break
            if not np.isfinite(err) or it==40:raise ArithmeticError(('refinement failed',log))
            # Right preconditioned GMRES, independent Arnoldi basis for each drive.
            basis[:,0]=(rhs.view(16,-1)/mag.clamp_min(1e-30)[:,None]).to(torch.complex64)
            h=torch.zeros(16,order+1,order,device='cuda',dtype=torch.complex64)
            for j in range(order):
                v=basis[:,j].reshape(shape)*p
                a=(v-green(reduced*v)).reshape(16,-1,1)
                A=basis[:,:j+1]
                for _ in range(2):
                    z=torch.bmm(A.conj(),a)
                    a=a-torch.bmm(A.transpose(1,2),z)
                    h[:,:j+1,j]+=z[:,:,0]
                length=torch.linalg.vector_norm(a[:,:,0],dim=1)
                h[:,j+1,j]=length
                basis[:,j+1]=a[:,:,0]/length[:,None].clamp_min(1e-24)
            small=h.cpu().numpy().astype(np.complex128)
            e0=np.eye(order+1)[:,0]
            al=tensor(np.stack([np.linalg.lstsq(q,e0,rcond=1.e-12)[0] for q in small]),torch.complex64)
            delta=torch.bmm(al[:,None,:],basis[:,:order]).reshape(shape).to(torch.complex128)
            f=f+P*delta*mag[:,None,None,None,None]
        return f,log
    def terminal(f,x,g):
        field=f.cpu().numpy().reshape(16,3,-1)
        Z=m._Z0+m.port_factor*(m._B128_t@(field*m.alpha*x).reshape(16,-1).T)
        I=np.eye(16,dtype=complex)
        inv=np.linalg.solve(I+Z,I)
        S=I-2*inv
        active=np.array([0,4,8,12])
        passive=np.setdiff1d(np.arange(16),active)
        amp=np.zeros((24,16),complex)
        amp[:,passive]=g
        L=np.linalg.solve(I[None,:,:]-amp[:,:,None]*S[None,:,:],np.tile(I[:,active],(24,1,1)))
        full_=(S[active]@L)[:,*np.triu_indices(4)].reshape(-1)
        return field,inv@L,full_,rel(Z,Z.T)
    def cross(a,b,d):
        # a,b are the right and left solutions. The material difference divided by t is d.
        dz=m.port_factor*m.alpha*((b[0]*d).reshape(16,-1)@a[0].reshape(16,-1).T)
        y=2*(b[1].transpose(0,2,1)@dz@a[1])
        return y[:,*np.triu_indices(4)].reshape(-1)
    arr={};records=[]
    with np.load('eval.npz') as z:
        gamma=z['gamma']
        for i in range(5):
            x=z[f'x{i}'];stored=z[f't{i}'];d=z[f'y{i}']
            a=np.where(x<=2.75,np.maximum(d,0.),np.minimum(d,0.))
            b=a-d
            c0=time.perf_counter()
            f0,history=state(x,None)
            origin=terminal(f0,x,gamma)
            tangent=cross(origin,origin,d)
            arr[f't{i}']=tangent;arr[f'b{i}']=origin[2]
            print('origin',i,len(history),history[-1],rel(stored,tangent),flush=True)
            initial=[f0,f0]
            for k,size in enumerate([.16,.04,.01]):
                t=size/max(abs(d))
                sides=[];steps=[];res=[]
                pick=time.perf_counter()
                for j,offset in enumerate((a,b)):
                    trial=x+t*offset
                    assert 0<=trial.min()<=trial.max()<=5.5
                    field,errors=state(trial,initial[j])
                    initial[j]=field
                    steps.append(len(errors)-1)
                    res.append(errors[-1])
                    trip=terminal(field,trial,gamma)
                    sides.append(trip)
                    arr[f'v{i}_{k}_{j}']=trip[2]
                direct=(sides[0][2]-sides[1][2])/t
                two=cross(*sides,d)
                arr[f'c{i}_{k}']=two
                ledger=dict(idx=i,level=k,amplitude=size,scale=t,base_iterations=len(history)-1,first_cycles=steps[0],
                   second_cycles=steps[1],max_field=max(*res,history[-1]),reciprocity=max(l[3] for l in sides+[origin]),
                   stored_vs_tight=rel(stored,tangent),direct_vs_tight=rel(direct,tangent),
                   cross_vs_tight=rel(two,tangent),direct_vs_cross=rel(direct,two),direct_vs_stored=rel(direct,stored),
                   pair_s=time.perf_counter()-pick,case_s=time.perf_counter()-c0,total_s=time.perf_counter()-tick,
                   cpu_s=time.process_time()-cpu,hardware=torch.cuda.get_device_name(),max_bytes=torch.cuda.max_memory_allocated())
                records.append(ledger)
                print('pair',i,k,ledger['max_field'],ledger['direct_vs_tight'],ledger['direct_vs_cross'],round(ledger['pair_s'],4),flush=True)
            np.savez_compressed('tight.npz',**arr)
            with open('tight.csv','w',newline='') as out:
                w=csv.DictWriter(out,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)
    print('closed',len(records),flush=True)
def check():
    rows=list(csv.DictReader((J/'tight.csv').open()))
    assert len(rows)==15
    with np.load(J/'tight.npz') as p:
        assert len(p.files)==55
        for q in rows:
            i,k=int(q['idx']),int(q['level'])
            with np.load(J/f'dev/val{i:02}_b1.npz') as v:
                d=v['directions'][1];u=v['u3_weak']
            t=float(q['amplitude'])/max(abs(d))
            pair=(p[f'v{i}_{k}_0']-p[f'v{i}_{k}_1'])/t
            ref=p[f't{i}'];two=p[f'c{i}_{k}']
            for key,err in dict(direct_vs_tight=rel(pair,ref),cross_vs_tight=rel(two,ref),direct_vs_cross=rel(pair,two),
                                stored_vs_tight=rel(u,ref),direct_vs_stored=rel(pair,u)).items():
                assert abs(err-float(q[key]))<1.e-10
            assert float(q['max_field'])<3e-11
    with (D/'evidence/tight.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    print('verified 15 pairs of high precision secants')
if __name__=='__main__':
    if sys.argv[1]=='pack':make(Path(sys.argv[2]))
    elif sys.argv[1]=='compute':compute()
    elif sys.argv[1]=='review':check()
    else:raise ValueError('pack, compute or review')
