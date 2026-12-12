"""Lossy reciprocal modal counterexamples, exact spectra, affine solves and local GN."""
from pathlib import Path
from time import perf_counter,process_time
import csv,json,os
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from numpy.linalg import norm,inv,eigvals,solve
from scipy.optimize import minimize_scalar
OUT=Path(__file__).resolve().parent/'results'
OUT.mkdir(exist_ok=True)
I=np.eye(4); P=np.eye(2)
SCALE=.05; R0=.25; BETA=.6; GAMMA=.25
QSET=[5,20,100,500,2000]
KINDS=['bright','dark','mixed']
ARMS=['Born','P-Born','CIE','PS-CIE','PR','P-PR','DR','P-DR']
def store(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
def model(kind,q,y):
    h=np.diag([1.,.45,.30,.20])
    w=np.zeros((4,2))
    w[0,0]=.4;w[1,1]=.25
    if kind=='dark':
        h[1,1]=1.;w[1,1]=0.;w[2,1]=.25
    if kind=='mixed':
        h[1,1]=1.;h[1,0]=h[0,1]=.2;w[0,0]=1.;w[1,1]=0.;w[2,1]=.25
    d=I/(2*q)
    a=h-I-1j*d
    t=inv(a)
    g0=SCALE*t
    b=1j*np.sqrt(SCALE)*t@w
    c=1j*b.T
    z=R0*P-1j*w.T@t@w
    u=solve(P+y*z,y*P)
    g=g0-b@u@c
    damp=d+w@(P*y/(1+R0*y))@w.T
    poles=eigvals(h-1j*damp)
    direct=SCALE*inv(h-I-1j*damp)
    assert norm(g-direct)<2e-10*norm(direct)
    assert np.min(np.linalg.eigvalsh((z+z.conj().T)/2))>=-1e-10
    return g0,b,c,z,u,g,poles,norm(g-direct)/norm(direct)
def rad(m):return float(abs(eigvals(m)).max())
def maps(g,x,arm):
    """Return transfer, affine multiplier and map from iterate to current."""
    if 'Born' in arm or 'CIE' in arm:
        beta=BETA if 'CIE' in arm else 0.
        r=x/(1+beta*x)
        return r*(g+beta*I),r*I,I
    a=.5 if 'DR' in arm else 1.
    v=inv(g+1j*GAMMA*I)
    w=I-2j*GAMMA*v
    s=(1+1j*GAMMA*x)/(1-1j*GAMMA*x)
    return (1-a)*I+a*s*w,a*(s-1)*I,v
def spectral():
    rows=[];scans=[];checks=[]
    for kind in KINDS:
        for q in QSET:
            for y in np.linspace(0,4,81):
                g0,b,c,z,u,g,poles,err=model(kind,q,y)
                scans.append(dict(kind=kind,q=q,y=y,norm_g=norm(g,2),rho_g=rad(g),
                                  width_min=(-poles.imag).min(),width_max=(-poles.imag).max(),
                                  undo_green=err,im_min=np.linalg.eigvalsh((g-g.T.conj())/(2j))[0],
                                  pole1=complex(poles[0]),pole2=complex(poles[1]),pole3=complex(poles[2]),pole4=complex(poles[3])))
                if round(20*y) not in (0,20,80):continue
                for x in range(1,11):
                    r=x/(1+BETA*x)
                    cie=maps(g,x,'CIE')[0]
                    dr=maps(g,x,'DR')[0]
                    pr=maps(g,x,'PR')[0]
                    row=dict(kind=kind,q=q,y=y,chi=x,beta=BETA,gamma=GAMMA,norm_g=norm(g,2),
                             born=rad(g*x),bare_gr=rad(g*r),cie=rad(cie),cie_sigma=norm(cie,2),
                             pr=rad(pr),pr_sigma=norm(pr,2),dr=rad(dr),dr_sigma=norm(dr,2))
                    rows.append(row)
                    if kind=='bright':
                        line=1/(2*q)+.16*y/(1+R0*y)
                        peak=SCALE/line
                        assert abs(row['norm_g']-peak)<1e-9
                        assert abs(row['cie']-r*np.hypot(BETA,peak))<1e-9
                    # Nonuniform material plus several independent, mutually coupled physical Norton loads.
                    vec=np.array([x,.67*x,.15,0.])
                    X=np.diag(vec)
                    eo=solve(I-g0@X,b)
                    ev=solve(I-g@X,b)
                    jo=X@eo;jv=X@ev
                    dv=c@jv
                    th=inv(P-u@dv)
                    assert norm(ev@th-eo)<1e-8*max(norm(eo),1e-15)
                    gv=g+1j*GAMMA*I
                    s=(I+1j*GAMMA*X)@inv(I-1j*GAMMA*X)
                    w=(g-1j*GAMMA*I)@inv(gv)
                    psi=solve(I-s@w,(s-I)@b)
                    jc=solve(gv,psi)
                    rx=solve(I+BETA*X,X)
                    jr=solve(I-rx@(g+BETA*I),rx@b)
                    for k in (0,1,2):
                        yk=(.3+.6*k)*P+np.array([[.1j,.09],[.09,.1-.2j]])
                        isrc=np.array([[1.,.25j],[-.3j,1.]])
                        ik=solve(P+yk@(z+dv@th),isrc)
                        direct=solve(np.block([[I-g0@X,-b],[yk@c@X,P+yk@z]]),
                                     np.vstack((np.zeros((4,2)),isrc)))
                        e=ev@th@ik
                        v=z@ik+c@X@e
                        v0=z@direct[4:]+c@X@direct[:4]
                        checks.append(dict(kind=kind,q=q,y=y,chi=x,code=k,
                              reference_width=np.linalg.cond(P-u@dv),
                              excitation_rel=norm(ik-direct[4:])/norm(direct[4:]),
                              field_rel=norm(e-direct[:4])/norm(direct[:4]),port_rel=norm(v-v0)/norm(v0),
                              current_rel=norm(jv@th-jo)/norm(jo),pr_rel=norm(jc-jv)/norm(jv),
                              cie_rel=norm(jr-jv)/norm(jv)))
    store('modal_spectrum',rows);store('load_scan',scans);store('reference_check',checks)
    # Optimizer is diagnostic only. No target is used in the choice y=4 for paired iterations.
    choices=[]
    for kind in KINDS:
        for q in QSET:
            for x in (1,5,10):
                for arm in ('CIE','DR'):
                    def evaluate(y):
                        g=model(kind,q,y)[5]
                        return rad(maps(g,x,arm)[0])
                    ys=np.linspace(0,4,81)
                    values=np.array([evaluate(y) for y in ys])
                    i=int(values.argmin())
                    opt=minimize_scalar(evaluate,bounds=(ys[max(i-1,0)],ys[min(80,i+1)]),method='bounded')
                    value,choice=min((values[i],ys[i]),(opt.fun,opt.x))
                    choices.append(dict(kind=kind,q=q,chi=x,method=arm,grid_y=ys[i],grid_rho=values[i],
                                        local_y=choice,local_rho=value,open=values[0],matched=values[20],upper=values[-1]))
    store('load_opt',choices)
    return {k:max(a[k] for a in checks) for k in ['excitation_rel','field_rel','port_rel','pr_rel','cie_rel','current_rel']}
def loop():
    # Vectorise over distinct physical cases. Each case leaves the batch as soon as it stops.
    summary=[];traces=[]
    examples=[(a,q,x) for a in KINDS for q in QSET for x in range(1,11)]
    for arm in ARMS:
        y=4 if arm.startswith('P') and arm!='PR' else 0
        arr=[]
        for a,q,x in examples:
            g0,b,c,z,u,g,_,_=model(a,q,y)
            T,H,V=maps(g,x,arm)
            inc=np.hstack([b,I])
            arr.append((T,H@inc,V,g,inc))
        t,h,v,g,e=[np.array(col) for col in zip(*arr)]
        xs=np.asarray([s[2] for s in examples])[:,None,None]
        den=norm(xs*e,axis=1)
        state=h*0
        active=np.arange(len(examples))
        first=np.full((len(examples),2),-1)
        for step in range(2001):
            j=v[active]@state[active]
            res=norm(j-xs[active]*(e[active]+g[active]@j),axis=1)/den[active]
            pair=np.stack((res[:,:2].max(axis=1),res[:,2:].max(axis=1)),axis=1)
            first[active]=np.where((first[active]<0)&(pair<1e-8),step,first[active])
            rr=pair.max(axis=1)
            stop=(rr<1e-8)|(rr>=1e8)|(step==2000)
            take=np.ones_like(stop) if step<=50 or step%25==0 else stop
            for ix in np.flatnonzero(take):
                k=active[ix]
                kind,q,x=examples[k]
                line=dict(kind=kind,q=q,chi=x,arm=arm,y=y,step=step,port=pair[ix,0],body=pair[ix,1])
                traces.append(line)
                if stop[ix]:
                    reason='converged' if rr[ix]<1e-8 else ('growth' if rr[ix]>=1e8 else 'cap')
                    summary.append(dict(**line,status=reason,first_port=first[k,0],first_body=first[k,1],rho=rad(t[k])))
            active=active[~stop]
            if not len(active):break
            state[active]=t[active]@state[active]+h[active]
    assert len(summary)==len(examples)*len(ARMS)
    store('affine',summary);store('affine_trace',traces)
def power(z):return P-2*inv(z+P)
def inverse():
    """Real one-parameter GN. A rejected inner solve never supplies an outer step."""
    logs=[];summary=[]
    for q in QSET:
        for truth in range(1,11):
            kind='bright'
            g0,b,c,z,*_=model(kind,q,0)
            def exact(x):
                e=solve(I-x*g0,b)
                return power(z+c@(x*e)),e
            data=exact(truth)[0]
            scale=norm(data-power(z))
            for arm in ['direct']+ARMS:
                y=4 if arm in ('P-Born','PS-CIE','P-PR','P-DR') else 0
                g0,b,c,z,u,g,_,_=model(kind,q,y)
                x=.75
                cost=0;evals=0
                for step in range(21):
                    pred,eo=exact(x);evals+=1
                    err=norm(pred-data)/scale
                    line=dict(q=q,truth=truth,arm=arm,y=y,step=step,x=x,rel_x=abs(x-truth)/truth,
                              rel_s=err,inner_total=cost,exact_checks=evals,inner_n=0,original_res='',
                              direct_res=norm(eo-b-g0@(x*eo))/norm(b))
                    if arm=='direct':line['original_res']=line['direct_res']
                    logs.append(line)
                    if err<=1e-7:
                        reason='converged';break
                    if step==20:
                        reason='cap';break
                    if arm!='direct':
                        t,h,v=maps(g,x,arm)
                        rhs=h@b;st=np.zeros_like(rhs)
                        for n in range(1,2001):
                            st=t@st+rhs
                            j=v@st
                            eps=norm(j-x*(b+g@j))/norm(x*b)
                            if eps<1e-9 or eps>1e8:break
                        cost+=n
                        line.update(inner_n=n,inner_total=cost,loaded_res=eps,original_res='')
                        if eps>=1e-9:
                            reason='inner_growth' if eps>1e8 else 'inner_cap';break
                        jo=j@inv(P-u@c@j)
                        eo=jo/x
                        residual=norm(eo-b-g0@jo)/norm(b)
                        line['original_res']=residual
                        if residual>1e-6:
                            reason='failed_audit';break
                    right=inv(z+c@(x*eo)+P)
                    jac=2j*right@(eo.T@eo)@right
                    dx=-np.vdot(jac,pred-data).real/(np.vdot(jac,jac).real+1e-14)
                    for half in range(13):
                        trial=np.clip(x+dx/2**half,0.01,12.)
                        evals+=1
                        if norm(exact(trial)[0]-data)/scale<err:
                            x=trial;break
                    else:
                        reason='no_descent';break
                summary.append(dict(**line,status=reason,all_checks=evals))
    store('inverse',summary);store('inverse_trace',logs)
def null_checks():
    # Symmetric H has a strict dark e2, heterogeneous X couples it back.
    g=np.diag([.4j,5j]); X=np.array([[1,.5],[.5,1]])
    entries=[]
    for y in (0,1,4):
        gv=inv(inv(g)-1j*np.diag([y,0.]))
        entries.append(dict(y=y,dark_norm=norm((gv-g)[:,1]),uniform_born=rad(gv),
                            coupled_born=rad(X@gv),leakage=abs((X@gv)[0,1])))
    store('dark_rotation',entries)
    # Lossless dark mode: raw PR is unitary, DR averages away rotation.
    z=-.5;x=2
    t=(1+1j*GAMMA*x)/(1-1j*GAMMA*x)*(z-1j*GAMMA)/(z+1j*GAMMA)
    return dict(pr_lossless=abs(t),dr_lossless=abs(.5*(1+t)),
                exact_pole='G=1/chi on a decoupled mode gives eigenvalue 1 also after averaging')
if __name__=='__main__':
    start=perf_counter();cpu=process_time()
    receipt={'reference':spectral(),'lossless':null_checks()}
    loop();inverse()
    receipt.update(wall_s=perf_counter()-start,cpu_s=process_time()-cpu,numpy=np.__version__)
    (OUT/'modal_checks.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(receipt)
