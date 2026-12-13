"""Score sealed predictions. Adjacent frequency points never count as independent DUTs."""
from engine import *
from scipy.special import logsumexp
from scipy.linalg import eigvals
from scipy.optimize import linear_sum_assignment
DENSE=np.linspace(.5,4,14001)
def data(batch):
    s=O/batch
    states=json.loads((s/'sealed.json').read_text())['states']
    if batch=='blind':
        rows=json.loads((s/'vault/key.json').read_text())
    elif batch=='legacy':
        challenge=json.loads((A/'challenge.json').read_text());fresh=json.loads((A/'fresh.json').read_text())
        rows=[dict(name=k,token=k,design=d) for k,d in [('f05',fresh[4]),('n04t1',challenge[3]),('n10',challenge[9])]]
    for r in rows:
        name,k,d=r['name'],r['token'],r['design']
        assert states[k]=='ok',(k,states[k])
        q,bg=[board_api.circuit(d,t,DENSE*1e9) for t in [True,False]]
        if batch=='blind':
            with np.load(s/'vault'/(k+'.npz')) as vault:
                np.testing.assert_allclose(q[::100],vault['q'],atol=2.e-11)
                x=vault['x']
        else:
            n=d['ports'];x=board_api.handoff(n,board_api.board(n,online=True),board_api.feed(F,n,2),q[::100])
        with np.load(s/'pred'/(k+'.npz')) as z:yield name,k,d,dict(z),q,bg,x
# Direct, conjugate-complete partial fractions and descriptor from the P8 offline scorer.
def expand_matrix(x,n):
    out=np.empty((*x.shape[:-1],n,n),complex)
    i,j=np.triu_indices(n)
    out[...,i,j]=out[...,j,i]=x
    return out
def unwrap(poles,c):
    # columns of R are exact complex upper-triangular residues
    p,r=[],[]
    k=3
    for a in poles:
        assert a.real<0 and a.imag>=0
        if a.imag==0:
            p.append(a);r.append(c[k])
            k+=1
        else:
            t=c[k]+1j*c[k+1]
            k+=2
            p.extend([a,a.conjugate()]);r.extend([t,t.conjugate()])
    assert k==len(c)
    return np.array(p,complex),np.array(r,complex).reshape(-1,c.shape[1])
def direct(c,poles,n,f=F):
    s=1j*np.asarray(f).reshape(-1,1)
    p,r=unwrap(poles,c)
    v=c[0]+c[1]*s+c[2]/s+(1/(s-p))@r
    return expand_matrix(v,n)
def interp(q):
    t=np.arange(14001)/100
    k=np.minimum(139,t.astype(int));a=(t-k)[:,None,None]
    return q[k]*(1.-a)+q[k+1]*a
def zeros(c,poles,ch):
    p,r=unwrap(poles,c)
    res=r[:,ch]
    if c[2,ch]!=0:
        p=np.r_[p,0j];res=np.r_[res,c[2,ch]]
    mask=abs(res)>0
    p,res=p[mask],res[mask]
    n=len(p)
    # Z(s)=sE-A.  Its scalar Schur complement is the selected entry of U.
    pair=np.zeros((n+1,n+1),complex)
    pair[:n,:n]=np.diag(p)
    pair[:n,-1]=1.
    pair[-1,:n]=-res
    pair[-1,-1]=-c[0,ch]
    diag=np.diag(np.r_[np.ones(n),c[1,ch]])
    z=eigvals(pair,diag)
    return z[np.isfinite(z)]
def descriptor(n,components):
    idx=1+max(max(a,b) for a,b,*_ in components)
    cap=idx+2*len(components)
    G,E=np.zeros((2,cap,cap))
    for a,b,kind,*val in components:
        h=np.zeros(cap);h[a]=1
        if b>=0:h[b]=-1
        if kind=='R':G+=50/val[0]*np.outer(h,h)
        if kind in ('C','PAR_LC'):E+=2*np.pi*.001*val[-1]*50*np.outer(h,h)
        if kind in ('C','R'):continue
        if kind=='PAR_LC':R,L,C=0,val[0],0
        elif kind=='SER_RL':R,L,C=*val,0
        elif kind=='SER_RC':R,L,C=val[0],0,val[1]
        elif kind=='SER_RLC':R,L,C=val
        else:raise ValueError(kind)
        k=idx;idx+=1
        G[:,k]+=h;G[k,:]+=h
        G[k,k]=-R/50;E[k,k]=-2*np.pi*L/50
        if C>0:
            G[k,idx]=G[idx,k]=-1.
            E[idx,idx]=2*np.pi*.001*C*50
            idx+=1
    return G[:idx,:idx],E[:idx,:idx]
def narrow(p):return (p.imag>=.5)&(p.imag<=4)&(abs(p)>=-40*p.real)
def modes(d,z,q):
    n=d['ports'];G,E=descriptor(n,d['background']+d['target_add'])
    t=G+1j*F_GHZ[:,None,None]*E
    check=t[:,:n,:n]-t[:,:n,n:]@np.linalg.solve(t[:,n:,n:],t[:,n:,:n])
    np.testing.assert_allclose(check,q[::100],rtol=1e-10,atol=1e-11)
    p=eigvals(-G[n:,n:],E[n:,n:]);p=p[np.isfinite(p)];p=p[narrow(p)]
    j=weights(z).argmax();v=z[f'p{j}'];v=v[narrow(v)]
    gap=np.abs(p[:,None]-v)/(-p.real[:,None])
    r,c=linear_sum_assignment(gap)
    return dict(actual=len(p),dominant=len(v),matched=int((gap[r,c]<.25).sum()),max_dist=max(gap[r,c],default=0.),peak_Q=max(abs(p)/(-2*p.real),default=0.))
def interval(z,err):
    # Each model's worst error is paired with an analytic weight upper bound over every closed subinterval.
    lam=np.linspace(.8,1.2,201)
    a=-.5*(z['sse']+lam[:,None]*z['klog'])
    margins=a[:,:,None]-a[:,None,:]
    upper=np.exp(-logsumexp(np.minimum(margins[1:],margins[:-1]),axis=1))
    return float(np.max(upper@np.asarray(err)))
def run(batch):
    rows=[];cand=[];points=[]
    for name,key,d,z,q,bg,x in data(batch):
        denom=norm(q-bg)
        err=lambda y:100*norm(y-q)/denom
        metrics={}
        for m in ['local','band']:
            metrics[m]=err(interp(z[m])).max()
            metrics[m+'_sample']=err(interp(z[m]))[::100].max()
            metrics[m+'_x']=100*rel(z[m+'_x'],x).max()
        n=int(z['n']);models=[];errors=[];base=weights(z)
        for i,w in enumerate(base):
            p=z['p'+str(i)];coef=z['c'+str(i)]
            assert vf.audit(p,coef,n)[0]['certified']
            u=direct(coef,p,n,DENSE)
            models.append(u);errors.append(err(u).max())
            cand.append(dict(object=name,model=i,order=z['orders'][i],sse=z['sse'][i],klog=z['klog'][i],
                    dense=errors[-1],w08=weights(z,.8)[i],w1=w,w12=weights(z,1.2)[i]))
        mix=lambda a:np.tensordot(weights(z,a),np.asarray(models),axes=1)
        y=mix(1.);np.testing.assert_allclose(y[::100],z['q'],rtol=1.e-9,atol=1.e-10)
        loss=err(y);indices=np.arange(len(loss))%100==0
        for a in [.8,1.,1.2]:
            points.append(dict(object=name,penalty=a,peak=err(mix(a)).max(),change=(100*norm(y-mix(a))/denom).max()))
        rows.append(dict(object=name,token=key,ports=n,kind=d.get('type','replay'),**metrics,pre=err(evaluate(z,DENSE,pre=True)).max(),
            sample=loss[indices].max(),between=loss[~indices].max(),dense=loss.max(),peak_GHz=DENSE[loss.argmax()],
            bound=interval(z,errors),change_bound=interval(z,[(100*norm(t-y)/denom).max() for t in models]),
            x=100*rel(z['q_x'],x).max(),s_abs=norm(cy(y)-cy(q)).max(),min_delta=min(denom),max_sse=z['e0'].max(),drop=z['drop'].sum(),jump=z['jump'].sum(),
            order=int(z['orders'][base.argmax()]),weight=base.max(),defect=z['defect'].max(),gn_cap=z['anchor_cap'],cpu=z['time'][1],wall=z['time'][0],
            vf_cpu=z['vf_cost'][1],**modes(d,z,q)))
        print(name,'q max %.5f upper %.5f X %.5f local %.4f'%tuple(rows[-1][j] for j in ['dense','bound','x','local']))
    wcsv(batch+'.csv',rows);wcsv(batch+'_models.csv',cand);wcsv(batch+'_penalty.csv',points)
def faults():
    batch=O/'fault'
    states=json.loads((batch/'sealed.json').read_text())['states']
    p=ROOT/'.artifacts'/K.name/'freq/vault'
    rows=[]
    for r in json.loads((p/'labels.json').read_text()):
        k=r['id'];obj=r['object']
        record=dict(id=r['observation_id'],key=k,group=r['condition'],object=obj+1,status=states[k])
        with np.load(batch/'pred'/(k+'.npz')) as z,np.load(p/f'{obj}.npz') as t:
            if states[k]=='ok':
                denom=norm(t['q']-t['bg'])
                for m in ('local','band','q'):
                    record[m]=100*np.max(norm(z[m]-t['q'])/denom)
                    record[m+'_x']=100*rel(z[m+'_x'],t['x']).max()
                noedit=not (z['drop'].any() or z['jump'].any() or z['shift'])
                record.update(noedit=int(noedit),detected=int(z['shift']==r['shift'] and set(np.flatnonzero(z['jump']))=={v+r['shift'] for v in r['jumps'] if 0<=v+r['shift']<141}),
                   drops=int(z['drop'].sum()),jumps=int(z['jump'].sum()),shift=int(z['shift']),cpu=z['time'][1],front_cpu=z['shared_profile_cost'][1],
                   front=r['front'],vf_cpu=z['vf_cost'][1],wall=z['time'][0],risk=float(np.sum(norm(z['q']-t['q'])**2)),x_risk=float(np.sum(norm(z['q_x']-t['x'])**2)))
        rows.append(record)
    wcsv('fault.csv',rows)
    for g in sorted(set(r['group'] for r in rows)):
        a=[r for r in rows if r['group']==g]
        print(g,len(a),sum(r.get('detected',0) for r in a),sum(r.get('noedit',0) for r in a),*[round(max(r.get(m,np.inf) for r in a),5) for m in ('q','q_x')])
if __name__=='__main__':
    for k in sys.argv[1:]:faults() if k=='fault' else run(k)
