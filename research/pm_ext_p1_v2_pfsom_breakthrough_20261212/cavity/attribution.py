"""Post-seal offline attribution of the historical and repeated material errors.
Only scalar projections leave this evaluator. Never imported by the optimizer.
"""
from itertools import product, combinations
import csv
from common import *
from network import upper_jac,real_rows
from third_state import table,lift
from scipy.linalg import svdvals

def analyse_case(geo,idx,sigma):
    oid=f'pmpc09_3d_{idx+1:02}'
    tag=f'{geo}__{oid}__truth__'
    with np.load(ANCHOR/(tag+'full.npz'),allow_pickle=False) as z:
        s=z['S12'];k=z['J_real']
    with np.load(ANCHOR/(tag+'switch.npz'),allow_pickle=False) as z:
        active=z['ports']
        assert np.allclose(s,z['S12'],atol=1.e-13,rtol=1.e-13)
        raw=z['gamma_used']; g=z['nominal_gamma']; j=z['J_real']
        truth=z['raw_material_truth']
        historical=z['raw_material_estimate']
        basis=z['right_singular_vectors'].T
        historical_weak=z['projected_error_weak']
        det,r,n=map(int,z['dimension_cutoffs'])
    assert r==156 and n==216
    passive=passive_indices(len(s),active)
    m=len(passive)
    lev=np.unique(g)
    assert len(lev)==3
    # Index by commanded state, preserving each switch's own physical value.
    value=np.empty((m,3),complex)
    for h in range(m):
        for q,t in enumerate(lev):
            choices=np.unique(raw[g[:,h]==t,h])
            assert len(choices)==1
            value[h,q]=choices[0]
    scale=.1*np.sqrt(n)/sigma
    E=np.eye(len(s))
    hh=np.array([np.outer(E[i]-a*s[:,i],E[i]-b*s[:,i])
                 for i,(a,_,b) in zip(passive,value)])
    h=upper((hh+hh.transpose(0,2,1))*.5).T
    H=np.block([[h.real,-h.imag],[h.imag,h.real]])
    lift0,_,rank,_=np.linalg.lstsq(k,H,rcond=1e-12)
    V=np.linalg.qr(lift0)[0]
    # Check both ranks directly in network coordinates, then verify the composition.
    b=lift(len(s))
    def network(code):
        mat=upper_jac(load(s,active,code,b)[1]).reshape(-1,b.shape[-1])
        return np.block([[mat.real,-mat.imag],[mat.imag,mat.real]])
    codes=np.zeros((1+m+m*(m-1)//2,m),int)
    for i,ids in enumerate([*combinations(range(m),1),*combinations(range(m),2)],1):
        codes[i,list(ids)]=2
    n2=network(value[np.arange(m),codes])
    n3=network(raw)
    def eff(a):
        d=svdvals(a)
        return int((d>d[0]*1e-12).sum())
    r2,r3=eff(n2),eff(n3)
    assert (rank,r2,r3,eff(H))==(156,140,156,16)
    closure=linalg.norm(n3@k-j)/linalg.norm(j)
    null_rel=linalg.norm(n2@(k@V))/linalg.norm(n2@k)
    assert closure<1e-9 and null_rel<1e-9
    R,I=np.split(k@V,2)
    dS=b@(R+1j*I)
    ids=np.array(list(product(range(3),repeat=m)))
    single=0.
    for i in range(0,len(ids),96):
        gamma=value[np.arange(m),ids[i:i+96]]
        dg=upper_jac(load(s,active,gamma,dS)[1])
        kk=np.concatenate((dg.real,dg.imag),axis=1)
        single=max(single,np.linalg.svd(kk,compute_uv=False)[:,0].max())
    original=scale*svdvals(j@V)[0]
    bound=np.sqrt(20)*scale*single
    assert original<=bound*(1+1e-10)
    result=dict(geometry=geo,object=oid,rank_full=rank,rank_binary=r2,rank_three=r3,
                thermal=det,composition_rel=closure,null_rel=null_rel,
                original=original,best20=bound,detectable_alignment=svdvals(basis[:det]@V)[0])
    preds={'historical':historical}
    for ver,names in [('L3',('dbim','root')),('L5',('dbim','root','root-unit'))]:
        for name in names:
            p=endpoint(geo,idx,name,ver+'/fits')
            with np.load(p,allow_pickle=False) as z:
                receipt=json.loads(str(z['receipt']))
                assert receipt['object']==oid and receipt['geometry']==geo and receipt['method']==name
                preds[ver+'_'+name]=z['x'].ravel()
    # Oracle lower bound for any additive correction in the fixed V, not necessarily feasible.
    Av=basis[det:r].T@(basis[det:r]@V)
    assert eff(Av)==16
    Aq=np.linalg.qr(Av)[0]
    records=[]
    for arm,x in preds.items():
        e=x-truth
        w=basis[det:r].T@(basis[det:r]@e)
        if arm=='historical':
            assert np.linalg.norm(w-historical_weak)<1e-10
        else:
            ver,name=arm.split('_',1)
            with (HERE/'evidence'/ver/'by_object.csv').open() as stream:
                record=next(r for r in csv.DictReader(stream) if r['method']==name and r['object']==oid and r['geometry']==geo)
            assert abs(normsq(w)-float(record['error_weak_energy']))<1e-9
        v=V@(V.T@w)
        total=normsq(truth)
        assert abs(normsq(w)-normsq(v)-normsq(w-v))<=1.e-11*total
        residual=w-Aq@(Aq.T@w)
        assert normsq(residual)<=normsq(w-v)+1e-9*total
        records.append(dict(geometry=geo,object=oid,arm=arm,W=normsq(w)/total,
                            W_V=normsq(v)/total,W_R=normsq(w-v)/total,oracle_min=normsq(residual)/total,
                            weak_over_error=normsq(w)/normsq(e),V_over_weak=normsq(v)/normsq(w)))
    return result,records

def main():
    for k in range(1,6):
        receipt=read_json(CACHE/f'L{k}/seal.json')
        assert len(receipt['rows'])==len(receipt['methods'])*12
    info=[];blocks=[]
    for g in GEOS:
        sigma=read_json(PARENT/g/'contract.json')['conditions'][COND]['thermal_sigma']
        for i in range(6):
            item,b=analyse_case(g,i,sigma)
            info.append(item);blocks.extend(b)
    table('anchors.csv',info)
    table('weak_blocks.csv',blocks)
    for g in GEOS:
        for key in ['original','best20','detectable_alignment']:
            a=[r[key] for r in info if r['geometry']==g]
            print(g,key,min(a),np.median(a),max(a))
        for arm in dict.fromkeys(r['arm'] for r in blocks):
            data=[r for r in blocks if r['arm']==arm and r['geometry']==g]
            print(arm,*[f"{np.median([r[k] for r in data]):.7f}"
                        for k in ['W','W_V','W_R','weak_over_error','V_over_weak']])
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
