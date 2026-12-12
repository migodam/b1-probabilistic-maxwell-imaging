"""Exact active/hidden field products, network factorization, and nonlinear path test."""
from core import *
I12=np.eye(12)
AB=np.triu_indices(12)
SYMBASIS=np.zeros((12,12,78))
SYMBASIS[AB[0],AB[1],np.arange(78)]=1
SYMBASIS[AB[1],AB[0],np.arange(78)]=1

def deriv(m,d,x,full=False):
    z,ec=e.material(*m,x)
    s,i=e.network(z,*old.oper(d))
    ja=e.jac(e.hfields(ec,i))
    il=2*np.sqrt(50.)*la.inv(z+(50+1j*d['tune'])*I12)
    h=(ec@il).reshape(len(x),3,12)
    js=-e.Q/2*np.einsum('qci,qcj->ijq',h,h,optimize=True)
    jfull=js[AB]
    hidden=e.perm(d['active'])[4:]
    a,b=hidden[np.triu_indices(8)[0]],hidden[np.triu_indices(8)[1]]
    jh=js[a,b]
    mul=.1*np.sqrt(len(x))/SIG
    k,l=mul*e.real(ja),mul*e.real(jh)
    if not full: return k,l
    # Derive the physical admittance chart independently through the matched power waves.
    mat=e.all_s(z,d['tune'])
    xg=e.loads(d['off'],0)[:,4:]
    gamma=(xg-50)/(xg+50)
    tr=np.zeros((len(gamma),12,4),complex)
    tr[:,d['active']]=np.eye(4)
    tr[:,hidden]=np.linalg.solve(np.eye(8)-gamma[:,:,None]*mat[np.ix_(hidden,hidden)],
                                         gamma[:,:,None]*mat[np.ix_(hidden,d['active'])])
    c=np.einsum('kia,ijq,kjb->kabq',tr,SYMBASIS,tr,optimize=True)
    c=c[:,e.U[0],e.U[1],:].reshape(-1,78)
    chart=np.block([[c.real,-c.imag],[c.imag,c.real]])
    bfull=mul*e.real(jfull)
    err=rel(k,chart@bfull)
    assert err<1.e-9
    return k,l,bfull,chart,err


def path(m,d,x0,x1,true_delta):
    for n in [6,10,16,24,36]:
        x,w=np.polynomial.legendre.leggauss(n)
        k=h=0.
        for alpha,wt in zip((x+1)/2,w/2):
            a,b=deriv(m,d,x0+(x1-x0)*alpha)
            k+=wt*a;h+=wt*b
        diff=(x1-x0)/(.1*np.sqrt(len(x0)))
        err=[rel(op@diff,dy) for op,dy in zip((k,h),true_delta)]
        if max(err)<1.e-8: return k,h,n,max(err)
    raise ArithmeticError(err)


def projections(A,H,name,anchor,obj,archive,thresholds,delta=None,actual=None):
    u,s,v=la.svd(A,full_matrices=False)
    # v has a complete set of right vectors for all n used here.
    h=H@v.T
    g=la.svdvals(H)
    energy=np.sum(h*h,axis=0)
    tag=f'{name}_{anchor}_{obj[-2:]}'
    val=la.svdvals(h/np.hypot(1,s))
    archive[tag+'_sa']=s;archive[tag+'_sh']=g
    archive[tag+'_hidden_energy']=energy;archive[tag+'_posterior_sv']=val
    machine_tol=np.finfo(float).eps*max(A.shape)*s[0]
    rec=dict(arm=name,anchor=anchor,object=obj,active_rank=int((s>=1).sum()),hidden_rank=int((g>=1).sum()),
             active_machine=int((s>machine_tol).sum()),smax=s[0],tail=s[-1],tol=machine_tol,
             weak_H_energy=np.sum(energy[s<1])/energy.sum(),weak_H_F=np.sqrt(np.sum(energy[s<1])),
             weighted_H_energy=np.sum(val**2)/energy.sum(),weighted_H_F=la.norm(val),weighted_H_max=val[0],
             hidden_first=g[0],hidden_frob=la.norm(g))
    for threshold in (.5,1,2):
        weak=s<threshold
        lh=la.svdvals(h[:,weak])
        thresholds.append(dict(arm=name,anchor=anchor,object=obj,threshold=threshold,
                weak_count=int(weak.sum()),hidden_weak_max=lh[0],
                hidden_weak_rank=int((lh>=1).sum()),weak_H_energy=energy[weak].sum()/energy.sum(),
                weak_H_F=np.sqrt(energy[weak].sum())))
        if threshold==1:
            rec.update(weak_H_max=lh[0],weak_H_rank=int((lh>=1).sum()))
            archive[tag+'_weak_H_sv']=lh
    if delta is not None:
        # delta is in physical contrast units. A,H are dimensionless and normalized by sx.
        coeff=v@delta/(.1*np.sqrt(len(delta)))
        weak=s<1
        rec['err2_weak_share']=float(np.dot(coeff[weak],coeff[weak])/np.dot(coeff,coeff))
        archive[tag+'_coefs']=coeff
        for p,op,exact in zip(('A','H'),(A,H),actual):
            value=op@delta/(.1*np.sqrt(len(delta)))
            vweak=op@v[weak].T@coeff[weak]
            vstrong=value-vweak
            archive[tag+'_'+p+'_error']=np.stack([vstrong,vweak,exact])
            rec.update({p+'_linear_error':rel(value,exact),
                 p+'_weak_norm':la.norm(vweak),p+'_strong_norm':la.norm(vstrong),
                 p+'_weak_ratio':la.norm(vweak)/la.norm(value),
                 p+'_tmp_cross':2*vweak@vstrong/(value@value)})
    return rec


def audit(A,H,ys,chart,err,key,archive):
    # Structural kernel: every perturbation invisible to the full 12-port S also
    # leaves all readouts unchanged. Its generic dimension is p-156 for p>=156.
    u,s,v=la.svd(ys,full_matrices=True)
    sv=la.svdvals(chart)
    rank=min(ys.shape)
    st=np.finfo(float).eps*max(ys.shape)*s[0]
    tol=np.finfo(float).eps*max(chart.shape)*sv[0]
    null=v[rank:].T
    ann=lambda op:la.norm(op@null)/la.norm(op) if null.size else 0.
    archive[key+'_full_sv']=s
    archive[key+'_chart_sv']=sv
    return dict(network_rel=err,full_small=s[-1],full_tol=st,chart_small=sv[-1],chart_tol=tol,
       full_machine=int((s>st).sum()),chart_machine=int((sv>tol).sum()),
       full_null_dims=null.shape[1],A_on_full_null=ann(A),H_on_full_null=ann(H))


def tangents():
    start=now()
    ref=parents()
    rows=[];test=[];data={};errors=[]
    for name in NAMES:
        d=D[name]
        legal,score,fit,_=oldset(name)
        m,m6=fixture(name),fixture(name,6)
        for i,obj in enumerate(CASES):
            x0=project(ref['fine'][i])
            x1=fit['x'][i]
            tr=ref['truth'][i].ravel()
            pred=evaluate(m,d,x1)
            ref5=evaluate(m,d,x0)
            act=[e.real(a-b)/SIG for a,b in zip(pred,ref5)]
            for model,anchor,x in [(m,'projection5',x0),(m6,'truth6',tr)]:
                A,H,b,l,err=deriv(model,d,x,True)
                rec=projections(A,H,name,anchor,obj,data,test,delta=x1-x0 if anchor=='projection5' else None,actual=act)
                rec.update(audit(A,H,b,l,err,f'{name}_{anchor}_{i+1:02}',data))
                if anchor=='truth6' and 'spectra' in score:
                    rec['historical_s_rel']=rel(score['spectra'][i],data[f'{name}_{anchor}_{i+1:02}_sa'])
                    assert rec['historical_s_rel']<1e-9
                rows.append(rec)
            A,H,n,err=path(m,d,x0,x1,act)
            rec=projections(A,H,name,'path5',obj,data,test,delta=x1-x0,actual=act)
            rec.update(gauss=n,path_err=err)
            rows.append(rec);errors.append(err)
        # Empty fixture is legal for design, but no candidate is selected here.
        for model,n in [(m,5),(m6,6)]:
            x=np.zeros(n**3)
            A,H,b,l,err=deriv(model,d,x,True)
            rec=projections(A,H,name,'empty'+str(n),'00',data,test)
            rec.update(audit(A,H,b,l,err,f'{name}_empty{n}_00',data))
            rows.append(rec)
        print(name,cost(start),flush=True)
    tab('tangents.csv',rows);tab('thresholds.csv',test)
    keys=['active_rank','hidden_rank','active_machine','smax','tail','weak_H_energy','weak_H_max','weak_H_rank',
          'weak_H_F','weighted_H_energy','weighted_H_F','weighted_H_max','hidden_frob','hidden_first']
    tab('alignment.csv',summary(rows,['arm','anchor'],keys))
    tab('transfer.csv',summary([r for r in rows if 'err2_weak_share' in r],['arm','anchor'],keys+[
          'err2_weak_share','H_weak_ratio','H_linear_error','H_weak_norm','H_strong_norm','A_weak_ratio','A_linear_error']))
    np.savez_compressed(OUT/'tangent_arrays.npz',**data)
    receipt('tangent',start,peak_path_residual=max(errors),peak_network=max(r.get('network_rel',0) for r in rows))
if __name__=='__main__':tangents()
