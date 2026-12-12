"""Post-seal decomposition. Source of truth is isolated from every online step."""
from engine import (HERE,OUT,DATA,ARMS,IDS,ACTIVE,read_json,write_json,clock,cpu,np,epoch,as_json,
                    threadpool_limits,make_model,H2_FREQUENCY,z_to_s,load,audit,save_npz,save_csv,upper,rms)
from design import HOLDOUT_SIGMA

def witness(model,x,gamma):
    # One independent augmented load solve, then a directional derivative.
    active=ACTIVE[4]
    g=gamma[0]
    Z=np.divide(1+g,1-g,out=np.full_like(g,np.inf),where=np.abs(1-g)>0.)
    z,j,e=audit(model,x,jac=True)
    s,ds=z_to_s(z,j)
    loaded,jloaded=load(s,active,g[None],ds)
    za,ja=model.loaded_volume(x,active,Z,jac=True,audit=True)
    ea=model.last_audit['relative_state_residual']
    direct,jdirect=z_to_s(za,ja)
    rng=np.random.default_rng(5121264)
    direction=rng.normal(size=x.shape)*((x>1e-4)&(x<4.-1e-4))
    direction/=np.linalg.norm(direction)
    eps=1e-5
    def exact(w):
        z=model.loaded_volume(w,active,Z)[0]
        return z_to_s(z)[0]
    diff=(exact(x+eps*direction)-exact(x-eps*direction))/(2*eps)
    rel=lambda x,y:float(np.linalg.norm(x-y)/np.linalg.norm(y))
    proof=dict(open_state=e,loaded_state=ea,matched_wave_error=rel(loaded[0],direct),
             matched_jacobian_error=rel(jloaded[0],jdirect),
             finite_difference_error=rel(jloaded[0]@direction,diff))
    assert max(e,ea,proof['matched_jacobian_error'],proof['matched_wave_error'])<1e-9
    assert proof['finite_difference_error']<1e-6
    return proof

def main():
    seal=read_json(OUT/'seal.json')
    assert seal['prediction_seal'] and seal['complete'] and len(seal['rows'])==18
    verification=read_json(HERE/'verification.json')
    assert verification['endpoints']==18 and verification['checked_at']>=seal['forecast_at_epoch_s']
    t,c=clock(),cpu()
    with np.load(OUT/'predictions.npz') as f:
        x=f['x'].copy()
        forecasts={k:f[k] for k in ('h1','h2')}
        gamma=f['gamma'].copy()
    with np.load(DATA/'sealed.npz') as f:
        truth=f['truth'].copy()
        fine={k:f[k+'_clean'] for k in ('h1','h2')}
        noisy={k:f[k+'_raw'] for k in ('h1','h2')}
    contract=read_json(DATA/'contract.json')
    coarse={}
    residual=[]
    proofs={}
    rows=[]
    scale=np.sqrt(2.)*HOLDOUT_SIGMA
    for group in ('h1','h2'):
        model=make_model(contract['geometry'],1. if group=='h1' else H2_FREQUENCY,
                     holdout=group=='h1',geometry_config=contract['geometry_config'])
        waves=[]
        for label in truth:
            z,_,e=audit(model,label.reshape(-1))
            residual.append(e)
            s=z_to_s(z)[0]
            if group=='h1':waves.append(s[np.ix_([12,13],ACTIVE[4])])
            else:waves.append(load(s,ACTIVE[4],gamma)[0])
        coarse[group]=np.stack(waves)
        if group=='h2':
            proofs=witness(model,x[0,0].reshape(-1),gamma)
        for i,obj in enumerate(IDS):
            extract=lambda y: np.ravel(upper(y) if group=='h2' else y)
            mesh=extract(coarse[group][i]-fine[group][i])/scale
            noise=extract(fine[group][i]-noisy[group][i])/scale
            for j,arm in enumerate(ARMS):
                opt=extract(forecasts[group][i,j]-coarse[group][i])/scale
                actual=extract(forecasts[group][i,j]-noisy[group][i])/scale
                np.testing.assert_allclose(mesh+opt+noise,actual,rtol=1e-10,atol=1e-10)
                cross=2*np.vdot(opt,mesh).real/opt.size
                cosine=np.vdot(opt,mesh).real/(np.linalg.norm(opt)*np.linalg.norm(mesh))
                np.testing.assert_allclose(rms(actual-noise)**2,rms(opt)**2+rms(mesh)**2+cross,rtol=1e-10)
                rows.append(dict(object_id=obj,arm=arm,group=group,mesh_rms=rms(mesh),
                         estimate_rms=rms(opt),noise_rms=rms(noise),cosine=cosine,
                         cross_mean_square=cross,clean_rms=rms(mesh+opt),joint_rms=rms(actual),
                         label_noisy_rms=rms(mesh+noise)))
    save_npz(OUT/'postseal_coarse.npz',coarse)
    save_csv(HERE/'decomposition.csv',rows)
    median={}
    for group in ('h1','h2'):
        median[group]={}
        for arm in ARMS:
            sample=[r for r in rows if r['group']==group and r['arm']==arm]
            median[group][arm]={k:float(np.median([r[k] for r in sample])) for k in list(rows[0])[3:]}
    report=as_json(dict(post_seal=True,used_online=False,augmented_H2=proofs,max_coarse_state=max(residual),
               wall_s=clock()-t,cpu_s=cpu()-c,at_epoch_s=epoch(),medians=median))
    write_json(HERE/'decomposition.json',report)
    print(report,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
