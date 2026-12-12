"""Model-only two-point counterexamples. No test objects or held waves."""
from common import *
import csv
from network import real_rows,upper_jac
from inverse import _scattering

def pack(s):
    r=upper(s).ravel()
    return np.r_[r.real,r.imag]

def design(g):
    study=study_for(g)
    m=study.model
    z=study.arrays
    active=z['p4_active']
    gamma=z[COND+'_gamma']
    noise=study.contract['conditions'][COND]['thermal_sigma']
    config=study.contract['geometry_config']
    other=make_model(g,1.12,geometry_config=config)
    x=np.full(216,.45)
    s,jac=_scattering(m,x,True)
    k=real_rows(upper_jac(jac))
    _,s0,v=linalg.svd(k,full_matrices=True)
    assert s0[-1]>1.e-12*s0[0] and len(s0)==156
    wave,jwave=load(s,active,gamma,jac)
    kw=real_rows(upper_jac(jwave))
    _,sv,vt=linalg.svd(kw,full_matrices=True)
    s2,j2=_scattering(other,x,True)
    y2,jy2=load(s2,active,gamma,j2)
    k2=real_rows(upper_jac(jy2))
    kdet=int(np.sum(sv*.10*np.sqrt(len(x))>=noise))
    assert kdet<156
    null=v[156:].T
    V=v[:156].T
    table=[]
    def fields(y):
        q=_scattering(m,y,False)[0]
        q2=_scattering(other,y,False)[0]
        return q,load(q,active,gamma)[0],load(q2,active,gamma)[0]
    for mode,T in [('all_port_null',null),('coded_weak',vt[kdet:156].T)]:
        direction=T@linalg.svd(k2@T,full_matrices=False)[2][0]
        amp=.22/np.max(abs(direction))
        for i in range(16):
            y=x+amp*direction
            count=0
            # Lift the tangent into a constant-full-network fibre by correcting
            # only the 156 initial row coordinates. The prescribed component
            # in ker(k) is unchanged.
            if mode=='all_port_null':
                for _ in range(10):
                    q,dq=_scattering(m,y,True)
                    res=pack(q-s)
                    if np.linalg.norm(res)<2.e-14:break
                    corr=linalg.solve(real_rows(upper_jac(dq))@V,res)
                    y=y-V@corr
                    count+=1
                    if y.min()<.05 or y.max()>2.:break
            if y.min()>=.05 and y.max()<=2.:
                q,w,w2=fields(y)
                full_gap=np.linalg.norm(pack(q-s))
                gap=np.linalg.norm(pack(w-wave))/noise
                if (mode=='all_port_null' and full_gap<1.e-12 and gap<1e-7) or (mode=='coded_weak' and gap<=2.):
                    break
            amp*=.5
        else:raise ValueError(mode)
        drift=np.linalg.norm(y-x)
        off=np.linalg.norm(pack(w2-y2))
        row=dict(geometry=g,direction=mode,full_min_singular=s0[-1],full_max_singular=s0[0],
                 rank_threshold=1e-12*s0[0],effective_rank=kdet,amplitude=amp,backtracks=i,
                 nonlinear_corrections=count,min_x=y.min(),max_x=y.max(),material_gap=drift,
                 relative_minimax=drift/(np.linalg.norm(x)+np.linalg.norm(y)),
                 full_upper_gap=full_gap,coded_gap_sigma=gap,outband_absolute=off,
                 outband_relative_minimax=off/(np.linalg.norm(pack(y2))+np.linalg.norm(pack(w2))),
                 outband_gap_sigma=off/noise,training_ball_sigma=gap/2,
                 linear_gap_sigma=np.linalg.norm(kw@(y-x))/noise,
                 kernel_change=float(np.linalg.norm(null.T@(y-x))))
        print(row,flush=True)
        table.append(row)
        save(CACHE/'witness'/f'{g}_{mode}.npz',x=x,y=y,S=s,S1=q,F=wave,F1=w,F2=y2,F21=w2,
             k=k,kw=kw,k2=k2,sv=sv,direction=direction,thermal_sigma=noise)
    return table
if __name__=='__main__':
    with threadpool_limits(limits=1):
        rows=sum([design(g) for g in GEOS],[])
    loc=HERE/'evidence'/'witness.csv'
    loc.parent.mkdir(parents=True,exist_ok=True)
    with loc.open('w') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
