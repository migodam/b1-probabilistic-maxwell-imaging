"""Readout-only intervention, frozen pilot material, plus independent derivative check."""
from em import *
def check():
    n=6;rng=np.random.default_rng(25121202)
    x=rng.uniform(.03,1.3,size=(n,n,n))
    h=rng.normal(size=x.shape)
    for gal in (False,True):
        f=Maxwell(n,0,gal);s,j,d,dh=f.solve(x,True,all_tangent=True)
        ref,J,_,res=f.f.evaluate(x,jac=True)
        diff=lambda a,b:np.linalg.norm(a-b)/np.linalg.norm(b)
        mat=diff(ary(j),J[UPPER]);probe=diff(dh,J[16:,:16]);resp=diff(s,ref[:,:16])
        eps=.002
        a=f.solve(x+h*eps)[0];b=f.solve(x-h*eps)[0]
        fd=diff((a-b)[UPPER]/(2*eps),ary(j)@h.ravel())
        assert max(mat,probe,resp)<8.e-5 and fd<.005,(resp,mat,probe,fd)
        print('independent',gal,resp,mat,probe,fd,d,res,flush=True)
    return True
def readout(n,first=0,last=12):
    with np.load(OUT/'legal'/f'design{n}.npz') as z:g=z['gamma']
    fs=models(2*n,True)
    for i in range(first,last):
        v=('ideal','coded')[i%2];t=i//2;key=f'n{n}_{t}_{v}'
        path=OUT/'a1'/(key+'.npz')
        if path.exists():print('SAVED',path.relative_to(OUT),flush=True);continue
        out={}
        with np.load(OUT/'legal'/(key+'.npz')) as p:
            for name in ('x','scalar','BAE'):
                clear(fs)
                x=prolong(p[name])
                before=ledger(fs);t0=time.perf_counter()
                run=[f.solve(x) for f in fs]
                S=np.stack([q[0] for q in run])
                h1,h2=waves(S,g);delta=ledger(fs)-before;delta[3]=max(q[2] for q in run)
                out.update({name+'_'+k:a for k,a in dict(S=S,h1=h1,h2=h2,cost=delta,wall=time.perf_counter()-t0).items()})
                print('fixed',key,name,round(out[name+'_wall'],3),delta[2],delta[3],gpu_mem(),flush=True)
        save(path,**out,setup=sum(f.setup for f in fs),gpu=gpu_mem(),device=th.cuda.get_device_name() if DEVICE=='cuda' else DEVICE)
if __name__=='__main__':
    hardware();check()
    if len(sys.argv)>1:readout(*map(int,sys.argv[1:]))
    print('A1 completed')

