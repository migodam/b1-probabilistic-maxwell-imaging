"""Post-seal decomposition in C0 fit-tangent eigenmodes. No outcomes or target arrays used."""
from runtime import *
from scipy.linalg import eigh
from network import upper_jac,real_rows

def run():
    tick=clock()
    receipt=read_json(OUTPUT/'seal.json')
    assert receipt['prediction_seal']
    arms=receipt['arms']
    n=len(arms)
    mat=read_npz(OUTPUT/'materials.npz')
    pred=read_npz(OUTPUT/'predictions.npz')
    gamma=read_npz(DATA/'legal.npz',[KEY+'_gamma'])[KEY+'_gamma']
    noise=contract()['conditions'][KEY]['thermal_sigma']
    active=ACTIVE[4]
    groups={'fit':(model(12),200),'h1':(model(12,'h1'),8),'h2':(model(12,'h2'),80)}
    pairs=[('B','F'),('B','C0'),('B','D'),('B','Z')]
    tags=[a+'-'+b for a,b in pairs]
    result={g:np.empty((6,len(tags),2,d),complex) for g,(_,d) in groups.items()}
    records=[]
    print('SETUP',clock()-tick,flush=True)
    for i,obj in enumerate(IDS):
        m0=mat['m0'][i,0]
        ids=GROUP[(m0>0.)&(m0<4.)].ravel()
        u0=full(m0)
        J={}
        for group,(matrix,size) in groups.items():
            z,dz=matrix.forward(u0,jac=True,audit=True)
            S,dS=z_to_s(z,dz)
            if group=='h1':L=dS[np.ix_([12,13],active)]
            else:L=upper_jac(load(S,active,gamma if group=='fit' else pred['gamma'],dS)[1])
            J[group]=L.reshape(size,len(u0))[:,ids]
        K=real_rows(J['fit'])/noise
        K=K.reshape(len(K),-1,8)
        K-=K.mean(2)[:,:,None]
        K=K.reshape(len(K),-1)
        vals,V=eigh(K@K.T)
        H=vals>=PENALTY
        basis=K.T@(V[:,H]/np.sqrt(vals[H]))
        orth=float(np.max(abs(basis.T@basis-np.eye(H.sum()))))
        assert orth<1e-8
        for j,(a,b) in enumerate(pairs):
            d=mat['u'][i,arms.index(a)]-mat['u'][i,arms.index(b)]
            assert np.max(np.abs(avg(d)))<1.e-9
            d=d[ids]
            strong=basis@(basis.T@d)
            weak=d-strong
            for g in result:result[g][i,j]=np.stack((J[g]@strong,J[g]@weak))
            record=dict(object_id=obj,contrast=tags[j],visible=int(H.sum()),orthogonality=orth,
                 weak_material_fraction=np.linalg.norm(weak)/np.linalg.norm(d),
                 weak_fit_fraction=np.linalg.norm(K@weak)/max(np.linalg.norm(K@d),1.e-30),
                 weak_gain=np.linalg.norm(K@weak)/max(np.linalg.norm(weak),1.e-30),
                 weak_h1_fraction=np.linalg.norm(J['h1']@weak)/max(np.linalg.norm(J['h1']@d),1.e-30),
                 weak_h2_fraction=np.linalg.norm(J['h2']@weak)/max(np.linalg.norm(J['h2']@d),1.e-30))
            records.append(record)
            assert record['weak_gain']<=np.sqrt(PENALTY)+1.e-8
        print('WEAK',obj,orth,flush=True)
    save_npz(OUTPUT/'weak.npz',dict(tags=tags,parts=['visible','weak'],**result))
    save_csv(BASE/'weak_norms.csv',records)
    write_json(BASE/'weak_time.json',dict(elapsed_s=clock()-tick,epoch_s=epoch()))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
