"""A discrepancy between two proposals, propagated to an unmeasured frequency with no truth."""
import numpy as np
import torch
import math,time
from contract import held_probe_response,coded,UPPER,ACTIVE,load_transfer,take_upper
from inversion import probes,last_band,design,data_vec

def discrepancy(st,sigma,s70,e):
    begin=time.perf_counter()
    x=st.x
    w=18.*(sigma/s70)**2/np.minimum(2.,np.sqrt(.15**2+x*x))
    inv=(1.+x/3.)**4/(2.*w)
    G=st.jac[0]
    Di=torch.as_tensor(inv,device=G.device)
    t=torch.as_tensor(e,device=G.device)
    H=(G*Di[None,:])@G.T
    H.diagonal().add_(1)
    rhs=G@t
    y=torch.cholesky_solve(rhs[:,None],torch.linalg.cholesky(H)).flatten()
    d=t-Di*(G.T@y)
    err=float((G@d-y).norm()/rhs.norm().clamp_min(1.e-12))
    before=float(rhs.norm());after=float((G@d).norm())
    assert err<1.e-6 and after<=before*(1.+1.e-6)+1.e-10
    directions=np.stack([e,d.cpu().numpy()])
    return directions,dict(time_s=time.perf_counter()-begin,err=err,source=before,filtered=after,
                           step=float(np.linalg.norm(directions[0])),kept=float(np.linalg.norm(directions[1])))

def derivative(m,s,g,buf,d):
    w=buf['fields'].reshape(16,3,-1).astype(np.complex128)
    inv=np.linalg.solve(np.eye(16)+buf['impedance'],np.eye(16))
    dz=(w*d[None,None,:]).reshape(16,-1)@w.reshape(16,-1).T
    ds=2*m.port_factor*m.alpha*(inv@dz@inv)
    _,net=coded(s,g,derivative=True)
    raw=net@ds[UPPER]
    T=load_transfer(s,ACTIVE,g)
    other=take_upper(T.transpose(0,2,1)@ds@T)
    check=float(np.linalg.norm(raw-other)/max(1.e-12,np.linalg.norm(raw)))
    assert check<1.e-7
    return raw,check

# Follow inversion.predict, keeping the existing fifth-band fields only until both
# diagnostic tangent actions have been evaluated. No extra field solve is made.
def audited_forecast(st,eng,backend,directions,sigma):
    start=time.perf_counter()
    gamma=design()[0]
    fit=[];h1=[]
    for i,(m,b) in enumerate(zip(eng.model,st.records)):
        z0,receiver=probes(m)
        if b is None:
            assert not st.x.any()
            z=m._Z0;zc=z0
        else:
            assert np.array_equal(st.material.ravel(),b['x'])
            z=b['impedance']
            pol=(m.alpha*b['x']*b['fields'].reshape(16,3,-1)).reshape(16,-1)
            zc=z0+m.port_factor*receiver@pol.T
        zinv=np.linalg.solve(np.eye(16)+z,np.eye(16))
        s=np.zeros((18,18),complex)
        s[:16,:16]=np.eye(16)-2*zinv
        s[16:,:16]=zc@zinv
        fit.append(coded(s[:16,:16],gamma[i]))
        h1.append(held_probe_response(s,gamma[i]))
    hmodel=last_band(st.material.shape[0],backend)
    before=hmodel.ledger['green_apply_rhs']
    s,_,buf,err=hmodel.evaluate(st.material.ravel())
    if not np.isfinite(err) or err>1e-5:raise ArithmeticError('H2 PDE failure')
    fit=np.array(fit)
    check=float(np.linalg.norm(data_vec(fit-eng.y)-st.r))
    assert check<1.e-6
    alarm=time.perf_counter()
    plain,ck=derivative(hmodel,s,gamma[4],buf,directions[0])
    weak,dk=derivative(hmodel,s,gamma[4],buf,directions[1])
    rms=lambda y:float(np.linalg.norm(y)/(sigma*math.sqrt(2*y.size)))
    assert plain.shape==weak.shape==(240,)
    x=st.material.reshape(12,2,12,2,12,2).mean((1,3,5))
    return dict(x=x,weak=weak,plain=plain,material=st.material,h1=np.array(h1),h2=coded(s,gamma[4]),fit=fit),dict(
         risk_raw=rms(plain),risk=rms(weak),risk_check=max(ck,dk),risk_s=time.perf_counter()-alarm,
         forecast_s=time.perf_counter()-start,forecast_rhs=hmodel.ledger['green_apply_rhs']-before,
         readout_error=max(float(err),st.pde),fit_replay_diff=check)
