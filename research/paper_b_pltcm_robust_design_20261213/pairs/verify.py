"""Check archived waveform channels independently. Optional all-code inverse test."""
from pair_core import *
import csv
from scipy.special import ndtr

def read(name):
    with open(D/name) as fp:return list(csv.DictReader(fp))

def direct(z,f,codes):
    # Fully loaded reciprocal passive ports, 4 physically selected feeds, no generic solver calls.
    L=np.full((len(codes),12),50+h.tune(f),complex)
    L[:,d.hidden]=h.components(f)[codes]
    net=np.linalg.inv(z[None]+np.eye(12)[None]*L[:,:,None])
    A=np.eye(4)-100*net[:,d.active,:][:,:,d.active]
    return A[:,np.triu_indices(4)[0],np.triu_indices(4)[1]]

def checks(replay=False):
    t=d.clock()
    starts=read('starts.csv')
    ends=np.load(D/'endpoints.npz')
    assert len(starts)==len(ARMS)*8
    for i,(r,u) in enumerate(zip(starts,ends['u'])):
        assert r['arm']==ends['arm'][i] and r['start']==ends['start'][i] and int(r['dim'])==ends['dim'][i]
        assert abs(la.norm(u)-1)<1.e-10 and max(abs(u))*R/2<2+1.e-10
        if int(r['dim'])==8:
            u8=u.reshape(2,2,2,2,2,2).transpose(0,2,4,1,3,5).reshape(8,8)
            assert np.max(np.ptp(u8,axis=1))<1.e-10
    from additional import add_designs
    add_designs()
    montage=(starts,ends['u'])
    bonus=(read('additional_starts.csv'),np.load(D/'additional_ends.npz')['u'])
    record=[];nr=0
    for prefix,count,nwit in [('cross',110,11),('additional',60,12)]:
        res=read(prefix+'.csv');oracle=read('oracle.csv' if prefix=='cross' else 'additional_oracle.csv')
        raw=np.load(D/(prefix+'.npz'));wave=raw['wave'];Z=raw['Z'];U=raw['u']
        assert wave.shape==(count,4,3,20,10) and Z.shape==(count,4,3,12,12) and U.shape==(nwit,64)
        nr+=len(oracle)
        for i,r in enumerate(res):
            assert int(r['row_id'])==i
            source,dim,arm,n=r['source'],int(r['dim']),r['receiver'],int(r['n'])
            u=U[int(r['pair_id'])]
            if source=='odd':assert np.max(abs(u-ODD))<1.e-10
            else:
                chosen=montage if source in ARMS else bonus
                j=next(m for m,row in enumerate(chosen[0]) if row['arm']==source and int(row['dim'])==dim and row['start']==r['start'])
                assert np.max(abs(chosen[1][j]-u))<1.e-10
                if source==arm and n==8:
                    assert abs(float(chosen[0][j]['d_plan'])-float(r['d_plan']))<1.e-8
            direct_dist=[];maxima=[]
            for k,f in enumerate(h.FS):
                codes,route,w=plan(arm,f)
                wp,wm,v=wave[i,k]
                zp,zm,dz=Z[i,k]
                sp,sm=direct(zp,f,codes),direct(zm,f,codes)
                vw=np.sqrt(w)[:,None]/h.SIG
                direct_dist.append(la.norm((sp-sm)*vw)**2)
                assert la.norm(sp-wp)+la.norm(sm-wm)<1.e-8
                assert la.norm(v-(wp-wm)*vw)<1.e-7
                assert la.norm(zp-zm-dz)<1.e-7
                if source==arm or source=='odd':
                    a=[q for q in oracle if q['source']==source and int(q['dim'])==dim and q['receiver']==arm and int(q['n'])==n and float(q['GHz'])==f]
                    assert len(a)==1
                    best_id=int(a[0]['id'])
                    if replay:
                        ds=direct(zp,f,h.CODES)-direct(zm,f,h.CODES)
                        sqs=np.sum(abs(ds)**2,axis=1)/h.SIG**2
                        assert np.sqrt(sqs.max())-np.sqrt(sqs[best_id])<1.e-7
                        best=sqs.max()
                    else:
                        c=h.CODES[best_id:best_id+1]
                        best=la.norm(direct(zp,f,c)-direct(zm,f,c))**2/h.SIG**2
                    maxima.append(best)
            dp=np.sqrt(sum(direct_dist));d0=float(r['d_plan'])
            assert abs(dp-d0)<1.e-7 and abs(ndtr(d0*.5)-float(r['correct']))<1.e-11
            err=np.sqrt(20*sum(maxima))-float(r['d_oracle']) if maxima else 0.
            assert abs(err)<1.e-7
            record.append(dict(group=prefix,id=i,err_plan=dp-d0,err_upper=err))
    am=read('metal_tones.csv')
    ym=np.load(D/'metal.npz')['wave']
    assert len(am)==len(ym)==48
    for r,ys in zip(am,ym):
        w=plan(r['arm'],float(r['GHz']))[2]
        diff=la.norm((ys[0]-ys[1])*np.sqrt(w)[:,None])/h.SIG
        assert abs(diff-np.sqrt(float(r['d_plan_squared'])))<1.e-7
    assert max(abs(float(r['err_24'])) for r in read('extended.csv'))<1.e-8
    ray_rows=read('rays.csv')
    rays=np.load(D/'rays.npz')
    assert len(rays.files)==len(ray_rows)
    for k,r in zip(rays.files,ray_rows):
        v,a,b=rays[k]
        assert abs(la.norm(v)-float(r['d_exact']))<1.e-8
        assert abs(la.norm(a+b)-float(r['d_12']))<1.e-8
    triangle=np.load(D/'decomposition.npz')['S']
    for y,a in zip(triangle,read('decomposition.csv')):
        for k,l,m in [(1,0,'d_plus'),(2,0,'d_minus'),(1,2,'d_sign')]:
            distance=la.norm(np.stack([(yi[k]-yi[l])*np.sqrt(plan(a['arm'],f)[2])[:,None] for yi,f in zip(y,h.FS)]))/h.SIG
            assert abs(distance-float(a[m]))<1.e-7
    inv=read('observations.csv')+read('additional_observations.csv')
    assert len(inv)==len(set(r['observation_id'] for r in inv))==len(record)==170
    result=dict(pairs=len(set(r['object_id'] for r in inv)),cases=len(record),tone_maxima=nr,all_states=replay,
           plans_max_err=max(abs(r['err_plan']) for r in record),oracle_max_err=max(abs(r['err_upper']) for r in record),
           metal_tones=len(am),rays=len(ray_rows),**d.runtime(t))
    if replay and '--record' in sys.argv:
        d.dump(D/'check.json',result)
        d.table(D/'checked.csv',record)
    print(result,flush=True)
if __name__=='__main__':checks('--all' in sys.argv)

