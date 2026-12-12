"""Numerical transfer audit on an independent diagnostic object, without any test labels."""
from common import *
from common import _lbfgsb_step
from infer import load_layers
from contract import TARGETS,real_rows
import rf

Q=2.**-28
def rel(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))
def quant(a):
    return Q*(np.rint(a.real/Q)+1j*np.rint(a.imag/Q))
def general(y,blank):
    rng=np.random.default_rng(51331)
    def unit():
        a=rng.normal(size=(4,24,8,8))+1j*rng.normal(size=(4,24,8,8))
        return np.linalg.qr(a)[0]
    M=(unit()*np.geomspace(1.,3.,8))@unit()
    I=rf.I
    C=np.block([[I,-I],[I,I]])
    Ub=rf.cayley(blank)
    Y=Ub[:,:,None]+rf.Y
    Yall=np.concatenate([Y,rf.cayley(y)[:,:,None]],axis=2)
    pair=(C@M)[:,:,None]@np.concatenate([np.broadcast_to(I,Yall.shape),Yall],axis=-2)
    b,a=pair[...,:4,:],pair[...,4:,:]
    w=np.linalg.solve(a.swapaxes(-2,-1),b.swapaxes(-2,-1)).swapaxes(-2,-1)
    return rf.recover(w[:,:,:5],w[:,:,5],blank)[0],float(np.max(np.linalg.cond(a)))
def first(x,y,cal,sigma,weights):
    obj=make_problem(y,sigma)
    obj.use_bands(1)
    r,J=obj.evaluate(x)
    r2=r.copy()
    e=real_rows(take_upper(y[0]-cal[0]))/(sigma*np.sqrt(NC))
    # Recover the originally computed residual using the same order of subtraction on both inputs.
    base=coded(obj.snapshot[0],design()[0][0])
    r2[:len(e)]=real_rows(take_upper(base-cal[0]))/sigma/np.sqrt(NC)
    g=J.rmatvec(r); g2=J.rmatvec(r2)
    out=[]
    for cap in (1,5,10,20,40,60):
        def step(g):
            d,log=_lbfgsb_step(J,g,x,np.maximum(x-.8,0),np.minimum(x+.8,5.5),24/NC,cap)
            z=np.clip(x+.9*d,0.,5.5)
            return d,z,learned(x,z,weights),log
        u,v,m,s=step(g); p,q,n,t=step(g2)
        out.append(dict(cap=cap,abs_step_difference=float(np.linalg.norm(u-p)),relative_proposal=rel(q,v),
                        relative_prior_output=rel(n,m),ideal_steps=s['inner_iterations'],cal_steps=t['inner_iterations'],
                        loss_difference=abs(s['model_objective_change']-t['model_objective_change'])))
    return dict(relative_gradient=rel(g2,g),exact_minimizer_step_difference_bound=float(np.linalg.norm(g2-g)*NC/24.15),
                inner=out)
def solve(y,sigma,layers):
    obj=make_problem(y,sigma)
    x=start(); history=[]
    for t,p in enumerate(layers):
        z,stats=gn(obj,x,t)
        x=learned(x,z,p)
        history.append(x)
    obj.evaluate(x)
    return np.array(history),obj.max_state
def main():
    t0,p0=wall(),cpu()
    layers=load_layers()
    blank=symmetric(design()[1])
    checks=[]
    for i in range(SPLIT,TOTAL):
        with np.load(ART/'training'/f'{i:03d}.npz') as d:
            assert str(d['split'])=='diagnosis'
            y=d['y']; sigma=float(d['sigma'])
        if i==SPLIT:
            cal,_,_=rf.replay(y,blank)
            result=dict(index=i,quantum=Q,bent_rel=rel(cal,y),first=first(start(),y,cal,sigma,layers[0]))
        new,condition=general(y,blank)
        checks.append(dict(index=i,relative=rel(new,y),max_denom_cond=condition,
                           unequal=int(np.sum(quant(new)!=quant(y)))))
        if i==SPLIT:
            a,b=quant(y),quant(new)
            u,h1=solve(a,sigma,layers);v,h2=solve(b,sigma,layers)
            result.update(relative_rounding=rel(a,y),quantized_material_rel=[rel(o,r) for o,r in zip(v,u)],
                          max_state=max(h1,h2))
            write_npz(ART/'numeric_rollout.npz',ideal=u,full_gl=v)
    result['independent']=checks
    cases=[]
    with np.load(ART/'rf/reference_plane.npz') as r:
        for name in TARGETS:
            with np.load(SRC/'legal'/f'{name}.npz') as d:
                for snr in SNRS:
                    base=d[f'coded_{snr}'];alt=r[f'{name}_{snr}_cal']
                    cases.append(dict(target=name,snr=snr,unequal_upper=int(np.sum(take_upper(quant(base))!=take_upper(quant(alt))))))
    result.update(paired_input_only=cases,wall_s=wall()-t0,cpu_s=cpu()-p0)
    write_json(EVIDENCE/'stability.json',result)
    print(result)
if __name__=='__main__':main()
