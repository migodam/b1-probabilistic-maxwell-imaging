"""Post-hoc decomposition at x0, using only saved local fields. No additional inverse solves."""
from a_scores import *
from a_same import tv,load
def run():
    rows=[];t0=time.perf_counter()
    for b,i in itertools.product(BANDS,range(1,7)):
        z=qget(W/'same'/f'{b}_{i}_start.npz')
        y,_=data(i);x=z['x'];d=project(y,8).ravel()-x
        T,U=z['T'],z['U'];Lt=load(T)[1];Lu=load(U)[1]
        W0=z['fields'].reshape(6,512,3,16)
        J=np.einsum('fnki,fnkj->fnij',W0,W0)*z['alpha'][:,None,None,None]
        _,_,Q=tv(x)
        def hess(Lr):
            Z=(Lt[:,None]@J@Lr[:,None]*z['scale'][:,None,None,None]).transpose(0,2,3,1).reshape(-1,512)
            return (Z.conj().T@Z).real+.5*Q
        mats={'dynamic':hess(Lt),'refresh':hess(Lu)}
        for h,mat in mats.items():
            eig,B=np.linalg.eigh(mat)
            for g,load_type in itertools.product(mats,['native','shared']):
                rho=.3*(mat if load_type=='native' else mats['dynamic']).diagonal().mean()
                descent=-.5*z[g+'_native_gradient']
                a=(B.T@d)*(B.T@descent);v=a/(eig+rho)
                dx=np.linalg.solve(mat+rho*np.eye(len(x)),descent)
                assert np.isclose(v.sum(),d@dx,rtol=1e-9)
                if g==h:np.testing.assert_allclose(dx,z[h+'_'+load_type+'_free'],atol=1e-9)
                rows.append(dict(band=b,object=f'Y{i:02d}',gradient=g,curvature=h,loading=load_type,reg=rho,
                     cosine_before=cos(descent,d),cosine_free=cos(dx,d),cond_loaded=(eig[-1]+rho)/(eig[0]+rho),
                     pre_positive=a[a>0].sum(),pre_negative=a[a<0].sum(),pre_total=a.sum(),
                     post_positive=v[v>0].sum(),post_negative=v[v<0].sum(),post_total=v.sum(),
                     lower_gram=eig[0],upper_gram=eig[-1],replay_direct=d@dx))
    save(D/'A_curvature.csv',rows)
    for b,h,g,ld in itertools.product(BANDS,mats,mats,['native','shared']):
        z=[r['cosine_free'] for r in rows if (r['band'],r['curvature'],r['gradient'],r['loading'])==(b,h,g,ld)]
        print(b,'G',g,'H',h,ld,'median',round(np.median(z),5),'minmax',round(min(z),5),round(max(z),5))
    print('elapsed',time.perf_counter()-t0)
if __name__=='__main__':run()
