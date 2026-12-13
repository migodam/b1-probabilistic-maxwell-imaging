"""Same accepted estimates, independent open-current readout. Never selects by held-out waves."""
from audit import *
def replay():
    start=time();dest=ROOT/'replay';dest.mkdir(exist_ok=True)
    n=8
    f=fc*np.array(DEFAULT)
    # Independent implementation: solve for open J, then close only the drive block.
    cores=[]
    for raw in cavity(n,300,f=f,level=1):
        cores.append((raw[:-18,:-18].copy(),raw[:-18,-18:].copy(),raw[-18:,-18:]+np.eye(18)/3))
    sy=System([cores],f)
    def voltage(x):
        z=x.repeat_interleave(3,dim=1)[:,None,:,None]*sy.alpha
        a=eye(3*sy.n)-z*sy.G
        b=z*sy.B[...,:M]
        j=t.linalg.solve_ex(a,b,check_errors=True).result
        num=sq(b-a@j).sum(-2);den=sq(b).sum(-2)
        # Exactly zero medium: the current RHS and solution must both vanish.
        assert bool(((den>0)|((num==0)&(sq(j).sum(-2)==0))).all())
        error=(num/t.where(den==0,1.,den)).amax((1,2)).sqrt()
        assert float(error.max())<1e-8,error
        u=sy.D[...,:,:M]+sy.B.mT@j
        return (u@inv(eye(M)-1j*H0*u[...,:M,:])).cpu().numpy(),error.cpu().numpy()
    closed=System([build(n,300,f=f)],f)
    same=[];budget=[]
    for b,(q,items) in enumerate(specimens('primary')):
        vault=[dict(np.load(ROOT/'primary'/(basename(*r)+'.npz'))) for r in items]
        Y=np.load(trainfile('primary',b,'F16'))['S']
        for method,size in arms('primary',b):
            r=np.load(ROOT/'fit_primary'/(stem(b,method,size)+'.npz'))
            Ts,er=voltage(rt(r['x']))
            for j,(item,v) in enumerate(zip(items,vault)):
                i,q,e,s=item
                raw=norm(cal(Ts[j][:-1])-Y[j])/norm(Y[j]-cal(v['T0'][:-1]))
                delta=abs(raw-r['train'][j])
                assert delta<1.e-5,(i,method,delta)
                same.append(dict(obj=i,method=method,eps=e,open_res=er[j],delta=delta))
                np.savez_compressed(dest/f'{method}_{i}.npz',T=Ts[j])
            raw=r['raw'];clock=r['clock'][:,-1];states=r['states']
            for count in (1,5,10,20,30,40,50,60):
                if sum(clock<=45)<count:continue
                k=np.argmin(raw[:count],axis=0)
                x=states[k,np.arange(len(items))]
                Ts,er=fields(closed,rt(x))
                for j,(item,v) in enumerate(zip(items,vault)):
                    i,q,e,s=item
                    budget.append(dict(method=method,obj=i,eps=e,calls=count,wall=clock[count-1],
                              **stats(x[j],Ts[j],v,item)))
            print('current',b,method,round(time()-start,2),flush=True)
    save_csv(dest/'equal_calls.csv',budget)
    save_csv(dest/'independent.csv',same)
    archive('replay')
if __name__=='__main__':replay()

