"""Independent driving-point MNA descriptor. No estimator imports this file."""
from make_challenge import *
from scipy.linalg import eig
from scipy.optimize import linear_sum_assignment
import argparse
from score_a import OUT,read,store
def original(n,seed,target=True):
    rng=np.random.default_rng(73+100*seed+n)
    p=[]
    for i in range(n):
        r=[103.,71.,127.][seed]*rng.uniform(.73,1.28)
        p.extend([[i,-1,'R',r],[i,-1,'C',rng.uniform(.12,.52)],
                  [i,-1,'SER_RL',rng.uniform(125,230),rng.uniform(1.5,8.)]])
        if target and i%2==0:p.extend([[i,-1,'R',270+40*i],[i,-1,'C',.13+.04*i]])
    for j,(a,b) in enumerate(net.circuit_twin.ring_edges(n)):
        r=[143.,240.,97.][seed]*rng.uniform(.8,1.2)
        p.append([a,b,'SER_RLC',r,rng.uniform(.7,4),rng.uniform(.17,.72)])
        if target and j==0:p.append([a,b,'SER_RL',470,2.4])
    return p

def parts(name,target=True):
    if name.startswith('f'):
        d=json.loads((HERE/'fresh.json').read_text())[int(name[1:])-1]
        return d['ports'],d['background']+(d['target_add'] if target else [])
    if name[0]=='o':
        obs=PARENTS[int(name[1:])-1]
        n=int(obs[5])
        if obs not in P4N:return n,original(n,int(obs[10])-1,target)
        d=net.DESIGN['new_circuits'][P4N.index(obs)]
    else:d=NEW[int(name[1:])-1]
    return d['ports'],d['background']+(d['target_add'] if target else [])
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
def port_modes(name):
    n,components=parts(name)
    G,E=descriptor(n,components)
    # Entire sweep equivalence test on the parent circuit, before finding any pole.
    K=G+1j*net.F[:,None,None]*1e-9*E
    s=K[:,:n,:n]-K[:,:n,n:]@np.linalg.solve(K[:,n:,n:],K[:,n:,:n])
    ref=(net.circuit(json.loads((HERE/'fresh.json').read_text())[int(name[1:])-1],True) if name.startswith('f')
         else truth(name,net.F)[0])
    np.testing.assert_allclose(s,ref,rtol=5e-12,atol=5e-12)
    err=np.max(abs(s-ref))
    p,V=eig(-G[n:,n:],E[n:,n:])
    out=[]
    for a,v in zip(p,V.T):
        if not np.isfinite(a) or a.imag < -1e-10 or abs(a)<1e-8:continue
        b=(G+a*E)[:n,n:]@v
        res=-np.outer(b,b)/(v.T@E[n:,n:]@v)
        strength=np.linalg.norm(res)
        if strength<1e-11:continue
        assert a.real<0
        # Verify the residue by a shrinking complex contour in the frequency plane.
        radius=min(abs(a)*1e-4,np.min(abs(p[abs(p-a)>1e-9]-a))*.03 if (abs(p-a)>1e-9).any() else .001)
        dz=radius*np.exp(2j*np.pi*np.arange(32)/32)
        M=G+(a+dz[:,None,None])*E
        U=M[:,:n,:n]-M[:,:n,n:]@np.linalg.solve(M[:,n:,n:],M[:,n:,:n])
        calc=np.einsum('i,ijk->jk',dz,U)/len(dz)
        gap=np.linalg.norm(res-calc)/strength
        assert gap<1e-6,(name,a,gap)
        out.append(dict(object=name,center=a.imag,damping=-a.real,q=-abs(a)/(2*a.real),
                        norm_residue=strength,residue_check=gap,port_error=err))
    return sorted(out,key=lambda x:x['center'])
def narrow(t):
    return .5<=t['center']<=4. and t['q']>=20.
def compare(obj,mode,m,pr,truth):
    key=dict(object=obj,mode=mode,method=m)
    known=[q for q in truth if narrow(q)]
    fitted=[a for a in pr if narrow(a)]
    k,n=len(known),len(fitted)
    cost=np.zeros((k,n))
    for i,a in enumerate(known):
        for j,b in enumerate(fitted):
            cost[i,j]=np.hypot(a['damping']-b['damping'],a['center']-b['center'])/a['damping']
    record=dict(**key,actual=k,estimated=n)
    meta=[]
    for t,s in ((.25,'quarter'),(1.,'full')):
        ii,jj=linear_sum_assignment(np.where(cost<=t,cost,1e4))
        hits={i:j for i,j in zip(ii,jj) if cost[i,j]<=t}
        record['hits_'+s]=len(hits)
        record['missed_'+s]=k-len(hits)
        record['extra_'+s]=n-len(hits)
        if t==.25:
            for i,a in enumerate(known):
                j=hits.get(i)
                meta.append(dict(**key,side='physical',center=a['center'],damping=a['damping'],q=a['q'],
                    nearest=cost[i].min() if n else np.inf,match=0 if j is None else 1,
                    other=fitted[j]['center'] if j is not None else '',error=cost[i,j] if j is not None else ''))
            for j,b in enumerate(fitted):
                meta.append(dict(**key,side='fit',center=b['center'],damping=b['damping'],q=b['q'],
                    nearest=cost[:,j].min() if k else np.inf,match=int(j in hits.values()),other='',error=''))
    return record,meta
def main(check):
    modes={name:port_modes(name) for name in NAMES}
    flat=sum(modes.values(),[])
    print('Physical poles',len(flat),'narrow',sum(narrow(a) for a in flat),
          'max Y diff',max(a['port_error'] for a in flat),'max contour gap',max(a['residue_check'] for a in flat))
    for obj,items in modes.items():
        print(obj,[(round(q['center'],4),round(q['q'],2)) for q in items if narrow(q)])
    store('a_physical_modes.csv',flat)
    if check:return
    assert (RUN/'sealed.json').exists()
    summary=[];links=[]
    for obs in read('a_observations.csv'):
        name=obs['object']
        with np.load(RUN/'predictions'/(obs['token']+'.npz')) as z:
            for m in ('v1','minimal','robust','bic_only','hsv_only'):
                poles=z[m+'_poles']
                predicted=[dict(center=p.imag,damping=-p.real,q=abs(p)/(-2*p.real)) for p in poles]
                r,details=compare(name,obs['mode'],m,predicted,modes[name])
                summary.append(r);links.extend(details)
    store('a_match.csv',summary);store('a_matches_detail.csv',links)
    for m in ('v1','minimal','robust','hsv_only','bic_only'):
        sub=[x for x in summary if x['mode']=='clean' and x['method']==m]
        print(m,{k:sum(a[k] for a in sub) for k in ['actual','estimated','hits_quarter','hits_full']})
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--physical-only',action='store_true')
    main(parser.parse_args().physical_only)
