"""Additional offline audit of every raw holdout and every paired contrast.

No optimization or selection. Independent augmented port solves for all
18 endpoints, plus last-step sensitivity on the two edge-guided branches.
"""
from engine import (HERE,OUT,DATA,ARMS,IDS,ACTIVE,read_json,write_json,clock,cpu,np,epoch,as_json,
                    threadpool_limits,make_model,H2_FREQUENCY,z_to_s,load,audit,save_npz,save_csv,upper,rms,json,csv)
from design import HOLDOUT_SIGMA
SCALE=np.sqrt(2.)*HOLDOUT_SIGMA

def read(path,keys):
    with np.load(path,allow_pickle=False) as a:return {k:a[k] for k in keys.split()}

def direct(model,group,x,gamma,states):
    active=ACTIVE[4]
    if group=='h1':
        # Terminate the other eight probes at the 50 ohm reference; receivers
        # stay explicitly in this six-port impedance matrix.
        ids=np.r_[active,[12,13]]
        z,_=model.loaded_volume(x,ids,1.,audit=True)
        states.append(model.last_audit['relative_state_residual'])
        return z_to_s(z)[0][-2:,:4]
    result=[]
    for g in gamma:
        Z=np.divide(1+g,1-g,out=np.full_like(g,np.inf),where=np.abs(1-g)>0.)
        z,_=model.loaded_volume(x,active,Z,audit=True)
        states.append(model.last_audit['relative_state_residual'])
        result.append(z_to_s(z)[0])
    return np.stack(result)

def run():
    seal=read_json(OUT/'seal.json')
    assert seal['prediction_seal'] and read_json(HERE/'verification.json')['endpoints']==18
    t,c=clock(),cpu()
    pred=read(OUT/'predictions.npz','x h1 h2 gamma')
    truth=read(DATA/'sealed.npz','h1_raw h1_clean h2_raw h2_clean')
    coarse=read(OUT/'postseal_coarse.npz','h1 h2')
    contract=read_json(DATA/'contract.json')
    with (HERE/'scores.csv').open() as f:
        score={(r['object_id'],r['arm']):r for r in csv.DictReader(f)}
    states=[];rows=[];arrays={};per_arm=[]
    for group in ('h1','h2'):
        model=make_model(contract['geometry'],1. if group=='h1' else H2_FREQUENCY,
                     holdout=group=='h1',geometry_config=contract['geometry_config'])
        def vec(w):return np.ravel(upper(w) if group=='h2' else w)/SCALE
        def dot(u,v):return float(np.vdot(u,v).real/u.size)
        aug=np.empty_like(pred[group]);previous=np.empty_like(pred[group])
        for i,obj in enumerate(IDS):
            mesh=vec(coarse[group][i]-truth[group+'_clean'][i])
            noise=vec(truth[group+'_clean'][i]-truth[group+'_raw'][i])
            est={};res={};numerics={};sensitivity={};alt={}
            for j,arm in enumerate(ARMS):
                a=read(OUT/f'{obj}_{arm}.npz','trace_json probes')
                trajectory=json.loads(str(a['trace_json']))[0]
                pos=[k for k,r in enumerate(trajectory) if r['accepted']]
                x=a['probes'][pos[-1]]
                np.testing.assert_array_equal(x,pred['x'][i,j].reshape(-1))
                y=pred[group][i,j]
                aug[i,j]=direct(model,group,x,pred['gamma'],states)
                # A posteriori last-step sensitivity, outside any model selection.
                old=a['probes'][pos[-2]]
                Z,_,state=audit(model,old)
                S=z_to_s(Z)[0]
                if group=='h1':yp=S[np.ix_([12,13],ACTIVE[4])]
                else:yp=load(S,ACTIVE[4],pred['gamma'])[0]
                previous[i,j]=yp
                numerics[arm]=rms(vec(aug[i,j]-y))
                sensitivity[arm]=rms(vec(y-yp))
                est[arm]=vec(y-coarse[group][i])
                res[arm]=vec(y-truth[group+'_raw'][i])
                alt[arm]=vec(aug[i,j]-truth[group+'_raw'][i])
                np.testing.assert_allclose(res[arm],est[arm]+mesh+noise,rtol=1e-12,atol=1e-11)
                np.testing.assert_allclose(rms(res[arm]),float(score[obj,arm][group+'_noisy_rms_over_sigma']),rtol=1e-12)
                per_arm.append(dict(object_id=obj,group=group,arm=arm,augmented_discrepancy=numerics[arm],
                           last_update_wave_rms=sensitivity[arm],previous_state=state,raw_rms=rms(res[arm]),
                           replay_raw_rms=rms(alt[arm]),last_material_step=np.linalg.norm(x-old),
                           final_step_fraction=trajectory[pos[-1]]['relative_step']))
            for a,b in (('B','C'),('D','C'),('B','D')):
                delta=est[a]-est[b]
                term_est=dot(delta,est[a]+est[b])
                term_mesh=2*dot(delta,mesh)
                term_noise=2*dot(delta,noise)
                total=rms(res[a])**2-rms(res[b])**2
                sum_rms=rms(res[a])+rms(res[b])
                signed=rms(res[a])-rms(res[b])
                independent=rms(alt[a])-rms(alt[b])
                err=total-(term_est+term_mesh+term_noise)
                sep=numerics[a]+numerics[b]
                movement=sensitivity[a]+sensitivity[b]
                wave=rms(delta)
                assert abs(err)<1e-10
                assert abs(independent-signed)<=sep+1e-12
                rows.append(dict(object_id=obj,group=group,contrast=a+'-'+b,wave_distance=wave,
                    signed_rms_delta=signed,signed_replay_delta=independent,
                    estimate_square=term_est,mesh_cross=term_mesh,noise_cross=term_noise,
                    signed_square_delta=total,closure_error=err,sum_rms=sum_rms,
                    replay_wave_sum=sep,final_update_wave_sum=movement,
                    wave_over_replay=wave/max(sep,1e-30),score_over_replay=abs(signed)/max(sep,1e-30),
                    wave_over_last_update=wave/max(movement,1e-30),
                    score_over_last_update=abs(signed)/max(movement,1e-30),
                    sign_agrees=signed*independent>0))
        arrays[group+'_augmented']=aug
        arrays[group+'_penultimate']=previous
    save_npz(OUT/'postseal_ports.npz',arrays)
    save_csv(HERE/'signed.csv',rows);save_csv(HERE/'augmented.csv',per_arm)
    result=dict(post_seal=True,used_online=False,wall_s=clock()-t,cpu_s=cpu()-c,
               at_epoch_s=epoch(),augmented_solves=len(states),previous_point_open_solves=len(per_arm),
               max_augmented_state=max(states),max_gap=max(x['augmented_discrepancy'] for x in per_arm),
               max_closure=max(abs(x['closure_error']) for x in rows),sign_matches=sum(int(x['sign_agrees']) for x in rows))
    for group in ('h1','h2'):
        pick=[r for r in rows if r['group']==group and r['contrast']=='B-D']
        result[group]={k:[float(f([r[k] for r in pick])) for f in (np.min,np.median,np.max)] for k in (
          'wave_distance','signed_rms_delta','replay_wave_sum','final_update_wave_sum','wave_over_replay',
          'score_over_replay','wave_over_last_update','score_over_last_update')}
    record=as_json(result)
    write_json(HERE/'signed.json',record)
    print(record)

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
