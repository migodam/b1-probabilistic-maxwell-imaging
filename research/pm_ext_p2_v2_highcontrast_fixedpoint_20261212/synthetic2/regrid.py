"""Fixed geometry readout on two observation grids. Never used for selecting a geometry."""
from grid import *
from geometry import lattice, render
import tarfile
from pathlib import Path

class Readout(Grid):
    def __init__(self,n,f):
        super().__init__(n,(f,),held=True,fine=True)
        self.sites=t.cartesian_prod(*[t.arange(n,device=DEVICENAME,dtype=t.int32)]*3)
        self.source=tensor(self.fixtures[0]._B128_t,t.complex128)
        stencil=tensor(self.fixtures[0]._stencil,t.complex64)
        self.kernel=t.fft.fftn(stencil.to(t.complex128),dim=(-3,-2,-1))[None]
        self.coeff=stencil.reshape(6,-1)
        self.lat=lattice(n)
    def factor(self,ids,x,block=3072):
        # Assemble by thin strips. Three Cartesian components of each voxel are contiguous.
        xyz=self.sites[ids]
        n=len(ids)
        z=3*n
        chi=-x.to(t.complex64).reshape(1,n)
        matrix=t.empty((z,z),dtype=t.complex64,device=DEVICENAME)
        offsets=((0,1,2),(1,3,4),(2,4,5))
        for h in range(0,n,640):
            k=min(n,h+640)
            loc=0
            for c in xyz.unbind(1):loc=loc*self.p+(c[h:k,None]-c[None,:])%self.p
            tile=matrix[3*h:3*k,:].view(k-h,3,n,3)
            for a in range(3):
                for b in range(a,3):
                    v=self.coeff[offsets[a][b]][loc]*chi
                    tile[:,a,:,b]=v
                    if b!=a:tile[:,b,:,a]=v
        matrix.diagonal().add_(1.)
        panel=[]
        for h in range(0,z,block):
            k=min(z,h+block)
            lu,piv,info=t.linalg.lu_factor_ex(matrix[h:k,h:k])
            if int(info):raise ArithmeticError(('singular diagonal block',h))
            panel.append((h,k,lu,piv))
            if k<z:
                # W = A_ii^-1 A_it. Retain the original lower blocks for substitution.
                matrix[h:k,k:]=t.linalg.lu_solve(lu,piv,matrix[h:k,k:])
                for i in range(k,z,block):
                    j=min(z,i+block)
                    matrix[i:j,k:].addmm_(matrix[i:j,h:k],matrix[h:k,k:],alpha=-1.)
        def solve(rhs):
            out=rhs.to(t.complex64).contiguous().clone()
            for h,k,lu,piv in panel:
                out[h:k]=t.linalg.lu_solve(lu,piv,out[h:k])
                if k<z:out[k:].addmm_(matrix[k:,h:k],out[h:k],alpha=-1.)
            for h,k,_,_ in reversed(panel):
                if k<z:out[h:k].addmm_(matrix[h:k,k:],out[k:],alpha=-1.)
            return out.to(t.complex128)
        return solve
    def read(self,x,block=3072):
        t0=clock()
        n=self.size
        ids=t.nonzero(x>0).ravel()
        idx=(ids[:,None]+t.arange(3,device=DEVICENAME)[None,:]*n).reshape(-1)
        chi=x[ids].to(t.complex128)*self.fixtures[0].alpha
        solve=self.factor(ids,chi,block)
        b=self.source[:16]
        rhs=b[:,idx].mT
        y=solve(rhs)
        c=t.repeat_interleave(chi,3)
        normb=t.linalg.vector_norm(b,dim=1)
        j=t.zeros_like(b)
        checks=[]
        for step in range(6):
            j[:,idx]=(c[:,None]*y).mT
            E=b+self.green(j[None])[0]
            j[:,idx]=c[None,:]*E[:,idx]
            err=E-b-self.green(j[None])[0]
            rel=t.linalg.vector_norm(err,dim=1)/normb
            checks.append(float(rel.max()))
            if checks[-1]<1e-9:break
            y=y+solve(E[:,idx].mT-y)
        if not checks[-1]<1e-5:raise ArithmeticError(('panel LU residual',checks))
        D=self.fac[0]*arr(self.source@j.mT)
        asym=np.linalg.norm(D[:16]-D[:16].T)/np.linalg.norm(D[:16])
        D[:16]=.5*(D[:16]+D[:16].T)
        Z=self.z0[0,:,:16]+D
        Q=np.linalg.inv(np.eye(16)+Z[:16])
        S=np.eye(16)-2*Q
        detail=dict(checks=checks,nz=len(ids),ndof=len(idx),asym=float(asym),seconds=clock()-t0)
        return S,Z,Q,detail

def run(args):
    root=ART/args.tag
    receipt=json.loads((root/'sealed.json').read_text())
    assert receipt['complete']
    method='Mesh-Port'
    cases=receipt['cases']
    with np.load(ART/'train'/args.tag/'design.npz') as design:codes=design['gamma']
    out=root/'readout'
    out.mkdir(parents=True,exist_ok=True)
    for n in args.grid:
        for kind in args.kind:
            tag=f'{kind}_{n}'
            hz=(4,) if kind=='h2' else range(4)
            t0=clock()
            models=[Readout(n,FREQUENCIES[i]) for i in hz]
            setup=clock()-t0
            times=[]
            paths=[]
            for ident in cases:
                p=out/(ident+'_'+tag+'.npz')
                if not p.exists():
                    f='predictions/full/'+ident+'_'+method+'.npz'
                    assert digest(root/f)==receipt['files'][f]
                    with np.load(root/f) as b:
                        family=str(b['family'])
                        pars=tensor(b['params'],t.float32)
                    x=render(family,pars,models[0].lat,n)[0]
                    values=[]
                    records=[]
                    for model,k in zip(models,hz):
                        if DEVICENAME=='cuda':t.cuda.empty_cache()
                        S,Z,Q,r=model.read(x)
                        pred=Z[16:]@Q@load_transfer(S,ACTIVE,codes[k]) if kind=='h1' else coded(S,codes[k])
                        values.append(pred)
                        records.append(dict(**r,frequency=FREQUENCIES[k]))
                        print(tag,ident,records[-1],flush=True)
                    write_npz(p,**{kind:np.stack(values) if kind=='h1' else values[0]},x=arr(x).reshape((n,)*3),
                         records=json.dumps(records),family=family,params=arr(pars),source_sha256=receipt['files'][f])
                with np.load(p) as b:times.extend(json.loads(str(b['records'])))
                paths.append(p)
            doc=out/(tag+'.json')
            write_json(doc,dict(tag=tag,method=method,cases=cases,seconds=clock()-t0,setup=setup,
                            solve_s=sum(q['seconds'] for q in times),script=digest(Path(__file__)),
                            files={p.name:digest(p) for p in paths}))
            archive=out/(tag+'.tgz')
            with tarfile.open(archive.with_suffix('.tmp'),'w:gz') as tar:
                for p in [doc,*paths]:tar.add(p,arcname=p.name)
            os.replace(archive.with_suffix('.tmp'),archive)
            print('done',tag,digest(doc),clock()-t0,flush=True)
            del models

def tiny_test():
    g=Readout(6,FREQUENCIES[4])
    x=((g.sites.float()-2.4).abs().amax(1)<2.).float()*4.
    s,z,q,d=g.read(x,block=33)
    ref=g.fixtures[0]
    xyz=np.column_stack(np.unravel_index(np.arange(g.size),(g.n,)*3))
    r=(xyz[:,None]-xyz[None,:])%g.p
    K=ref._stencil[:,r[...,0],r[...,1],r[...,2]]
    G=K[np.array([[0,1,2],[1,3,4],[2,4,5]])].transpose(0,2,1,3).reshape(3*g.size,-1)
    chi=ref.alpha*np.tile(arr(x).astype(float),3)
    b=ref._B128_t
    E=np.linalg.solve(np.eye(3*g.size)-G*chi[None],b[:16].T)
    Z=ref._Z0[:,:16]+ref.port_factor*(b@(chi[:,None]*E))
    d.update(Z_relative=float(np.linalg.norm(Z-z)/np.linalg.norm(Z)))
    assert d['Z_relative']<1e-8
    print(json.dumps(d,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--grid',nargs='+',type=int,default=[24,32])
    p.add_argument('--kind',nargs='+',default=['h2','h1'])
    a=p.parse_args()
    if a.tag=='test':tiny_test()
    else:run(a)
