"""Re-solve the twelve additional terminal materials, after their own seal."""
from run import *
def audit():
    meta=read_json(SUB/'seal.json')
    assert meta['prediction_seal'] and len(meta['rows'])==ND
    pred=read_npz(SUB/'predictions.npz')
    mat=read_npz(SUB/'materials.npz')
    start,c=clock(),cpu()
    scale=np.sqrt(2.)*HOLDOUT_SIGMA
    sf=np.sqrt(2.)*sigma()
    fit,h1,h2=[model(12,q) for q in ('fit','h1','h2')]
    active=ACTIVE[4]
    waves=[];rows=[]
    for i,obj in enumerate(OBJECTS):
        t=clock()
        u=mat['u'][i]
        _,g,_=observed(i)
        new=pred['gamma'][i]
        z,_=fit.forward(u,audit=True)
        f=upper(load(z_to_s(z)[0],active,g)[0])
        z,_=h1.loaded_volume(u,np.r_[active,12,13],1.,audit=True)
        a=z_to_s(z)[0][-2:,:4]
        z,_=h2.forward(u,audit=True)
        b=upper(load(z_to_s(z)[0],active,new)[0])
        state2=h2.last_audit['relative_state_residual']
        z,_=h2.loaded_volume(u,active,(1+new[0])/(1-new[0]),audit=True)
        first=upper(z_to_s(z)[0])
        row=dict(object_id=obj,fit_vie=fit.last_audit['relative_state_residual'],
                 h1_vie=h1.last_audit['relative_state_residual'],h2_vie=state2,
                 h2_first_vie=h2.last_audit['relative_state_residual'],fit_diff=rms(f-upper(mat['fit'][i]))/sf,
                 h1_diff=rms(a-pred['h1'][i])/scale,h2_diff=rms(b-upper(pred['h2'][i]))/scale,
                 h2_first_diff=rms(first-upper(pred['h2'][i])[0])/scale,elapsed_s=clock()-t)
        waves.append(dict(fit=f,h1=a,h2=b,h2_first=first))
        rows.append(row)
        print('AUDITED',obj,flush=True)
    save_csv(FOLDER/'precision.csv',rows)
    save_npz(SUB/'double.npz',{k:np.stack([sample[k] for sample in waves]) for k in waves[0]})
    write_json(FOLDER/'precision.json',as_json(dict(elapsed_s=clock()-start,cpu_s=cpu()-c,count=len(rows),
               epoch_s=epoch(),maxima={k:max(r[k] for r in rows) for k in list(rows[0])[1:-1]})))
if __name__=='__main__':
    with threadpool_limits(limits=1):audit()
