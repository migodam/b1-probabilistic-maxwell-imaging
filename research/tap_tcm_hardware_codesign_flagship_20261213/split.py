"""Post-freeze circuit test. Common inductor + short selectable branches, not a board model."""
import numpy as np,json
import hardware as h,design as d,model,stage,screen,pin,codesign
DB=d.DATA/'split_plans.json'
def parts(f,Q=50):
    x=2*np.pi*f*np.array([4.7,0.,3.3,3.9])/(1-(f/np.array([12.7,100,14.2,12.7]))**2)
    z=x*(1j+1/Q)
    return z[0],z[1:]+1.5
def bank(f,codes,r,Q=50,cp=.15):
    common,b=parts(f,Q)
    k=2 if f<3.01 else (1 if f<3.4 else 0)
    ix=h.ROUTES[r];n=len(ix);row=np.arange(n)[:,None]
    selected=np.full((n,12),k,int);selected[row,h.OTHERS[r]]=codes
    l=b[selected].copy();l[row,ix]+=50
    zoff=b-1.5+1/(1j*2*np.pi*f*cp*.001)
    yoff=(1/zoff).sum()-1/zoff[selected]
    u=1/(1+l*yoff)
    return common+l*u,ix,u[row,ix],1-100*(u*yoff)[row,ix],l,yoff
def gain(name,f):
    return 10**(-(.4 if f<=3 else .5)/20) if name=='S3' else 1.
def cfg(name,f,codes,r,w):
    z,ix,g,C,_,_=bank(f,codes,r)
    return z,ix,w,gain(name,f),g,C
def config(name,f):
    obj=json.loads(DB.read_text())[name][str(f)]
    return cfg(name,f,*(np.asarray(obj[k]) for k in ('codes','route','weights')))
def powers(arm,f,cal,codes,r):
    z,zb=cal;v=cfg(arm,f,codes,r,None)
    L,ix,_,t,g,C=v
    ds=h.upper(pin.solve(zb,v)[0]-pin.solve(z,v)[0])
    rows=np.arange(len(codes))[:,None]
    hidden=h.OTHERS[r]
    shift=L[0,ix[0,0]].imag
    ref=L.copy();ref[rows,hidden]=50+1j*shift
    b=-100*np.linalg.inv(z[None]+ref[:,:,None]*h.I)[rows[:,:,None],ix[:,:,None],hidden[:,None,:]]
    l=L[rows,hidden]-1j*shift
    b*=g[:,:,None]*t
    first=(b*((l-50)/(l+50))[:,None])@b.transpose(0,2,1)
    return np.stack([np.mean(abs(first)**2,axis=(1,2)),np.mean(abs(ds)**2,axis=1)],axis=1)
def actual(z,e,q,f,indices,route,t):
    # Same greedy selection as the main system, using the new exact circuit.
    J=[]
    for k in range(0,len(indices),32):
        idx=indices[k:k+32]
        c=cfg('S1',f,h.CODES[idx],route[idx],None)
        i=pin.solve(z,c)[1]*t
        J.append(d.jac(e,i,q).reshape(len(idx),10,4,2,4,2,4,2).sum((3,5,7)).reshape(len(idx),10,64))
    a=np.concatenate(J)
    return np.concatenate((a.real,a.imag),1)/h.SIG*.1
def pool(arm,f):
    r=np.arange(len(h.CODES))%16 if f!=3 and arm=='S3' else np.zeros(len(h.CODES),int)
    key=json.loads((d.DATA/'frozen_layout.json').read_text())['chosen']
    return powers(arm,f,stage.cal('S1' if arm=='S1' else key,f),h.CODES,r)
def design():
    rng=np.random.default_rng(131219)
    plans={name:{} for name in ('S1','S2','S3')}
    costs=[];js={k:[] for k in plans}
    for f in h.FS:
        st=d.clock()
        p=[pool(name,f) for name in plans]
        center,radius=screen.hull(p)
        print(f,center,radius,flush=True)
        if radius<=0:continue
        for name,P in zip(plans,p):
            obj,row=codesign.select(name,f,P,center,rng,circuit=(actual,gain(name,f)))
            c,r,w=[obj[k] for k in ('codes','route','weights')]
            plans[name][str(f)]=obj
            v=cfg(name,f,c,r,w)
            z,e,G,q=model.model('S1' if name=='S1' else 'S2',f)
            S,i=pin.solve(z,v)
            y,ix,g,C,l,yo=bank(f,c,r);zc=parts(f)[0]
            V=z@i+zc*i
            I=i+yo[:,:,None]*V
            rhs=2*np.sqrt(50)*v[3]*h.I[ix].transpose(0,2,1)
            err=max(d.rel(V+l[:,:,None]*I,rhs),d.rel(S,v[3]**2*np.eye(4)-np.sqrt(50)*v[3]*h.I[ix]@I))
            assert err<1.e-11
            sv=np.linalg.svd(S,compute_uv=False).max()
            jac=d.jac(e,i,q)*np.repeat(np.sqrt(w),10)[:,None]/h.SIG
            js[name].append(d.real(jac)*(.1*np.sqrt(512)))
            row.update(kcl=err,smax=sv,margin=radius,rank=sum(d.la.svdvals(js[name][-1])>=1),**{'time_'+k:v for k,v in d.runtime(st).items()})
            costs.append(row);st=d.clock();del G
    if min(len(v) for v in plans.values())<4:raise ValueError('infeasible calibration hull')
    for name,J in js.items():
        count=sum(d.la.svdvals(np.vstack(J))>=1)
        print(name,count)
        for r in costs:
            if r['arm']==name:r['rank4']=count
    d.dump(DB,plans);d.table(d.DATA/'split_echo.csv',costs)
if __name__=='__main__':design()
