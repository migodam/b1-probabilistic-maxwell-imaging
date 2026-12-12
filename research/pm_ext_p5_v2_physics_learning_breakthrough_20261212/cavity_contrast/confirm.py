"""Acquisition only. Reuse the previously specified fresh draw without inspecting outcomes."""
from runtime import *
from develop_inputs import specimen,noise,wave_noise
def generate():
    start,p=clock(),cpu()
    policy=spec()
    assert epoch()>policy['created_utc_s'] and (BASE/'FREEZE_ZH.md').is_file()
    out=OUTPUT/'confirmation'
    out.mkdir(exist_ok=False)
    c=contract()['conditions'][KEY]
    fit,s1,s2=(model(12,name) for name in ('fit','h1','h2'))
    active=ACTIVE[4]
    empty=z_to_s(s2._feed)[0]
    legal=[];protected=[];rows=[]
    for i,seed in enumerate(SEEDS):
        tic=clock()
        k=i%4
        x=specimen(k,seed-806052-k)
        rng=np.random.default_rng(seed+1900)
        code=rng.integers(0,3,(20,8));new=rng.integers(0,3,(8,8))
        tolerance=rng.uniform(.995,1.005,(8,3,3))
        gamma=loads(code,loss=2.,ron=2.)
        actual=loads(code,loss=2.,ron=2.,tolerance=tolerance)
        g2=loads(new,frequency=H2_FREQUENCY)
        f,_,physical=state(fit,x,False)
        a,b,info=bare(x)
        train=load(f,active,actual)[0]
        h1c=a[np.ix_([12,13],active)]
        h2c=load(b,active,g2)[0]
        y=train+c['thermal_sigma']*wave_noise(rng,20,4)
        h1=h1c+HOLDOUT_SIGMA*noise(rng,(2,4))
        h2=h2c+HOLDOUT_SIGMA*wave_noise(rng,8,4)
        legal.append(dict(code=code,gamma=gamma,y=y))
        protected.append(dict(truth_fine=x,truth=avg(x).reshape(6,6,6),h1_raw=h1,h1_clean=h1c,
               h2_raw=h2,h2_clean=h2c,h2_code=new,h2_gamma=g2,h2_empty=load(empty,active,g2)[0],
               tolerance=tolerance,s_train_clean=f,wave_clean=train,gamma_actual=actual))
        rows.append(dict(object_id=NEW[i],seed=seed,k=k,elapsed_s=clock()-tic,
                         pde=physical['pde'],**info))
        print('GENERATED',NEW[i],flush=True)
    merge=lambda rows:{k:np.stack([r[k] for r in rows]) for k in rows[0]}
    save_npz(out/'legal.npz',dict(objects=NEW,**merge(legal)))
    h1idx=np.stack(np.broadcast_arrays(np.array([12,13])[:,None],active))
    save_npz(out/'sealed.npz',dict(objects=NEW,seeds=SEEDS,h1_obs_indices=h1idx,h2_active=active,
        z_h1_empty=s1._feed,z_h2_empty=s2._feed,h1_empty=z_to_s(s1._feed)[0][np.ix_([12,13],active)],
        names=[f'fresh_{i+1:02}' for i in range(6)],**merge(protected)))
    write_json(out/'acquisition.json',as_json(dict(count=len(rows),rows=rows,lock_utc_s=policy['created_utc_s'],
                       wall_s=clock()-start,cpu_s=cpu()-p,at_epoch_s=epoch())))
if __name__=='__main__':
    with threadpool_limits(limits=1):generate()
