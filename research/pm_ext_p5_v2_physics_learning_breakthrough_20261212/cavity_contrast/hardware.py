"""Offline attribution only. True switch draws and reference materials enter after the joint seal."""
from grade import *
from readback import vectors
from tolerance import Whitening,STD,response_matrix,real

def source():
    assert read_json(OUTPUT/'seal.json')['prediction_seal']
    old=read_npz(DATA/'sealed.npz',['s_train_clean','p4_tolerance',KEY+'_wave_clean',KEY+'_gamma'])
    fresh=read_npz(OUTPUT/'confirmation'/'sealed.npz',['s_train_clean','tolerance','wave_clean','gamma_actual'])
    result=[]
    for i in range(6):result.append(tuple(old[k][i] for k in ('s_train_clean','p4_tolerance',KEY+'_wave_clean',KEY+'_gamma')))
    for i in range(6):result.append(tuple(fresh[k][i] for k in ('s_train_clean','tolerance','wave_clean','gamma_actual')))
    return result
def run():
    start=clock()
    seal,forecasts,mat=sealed()
    assert read_json(BASE/'verification.json')['count']==ND*len(seal['arms'])
    h=source()
    physical=[];closure=[];scores=[];fields=[]
    sigma0=sigma()
    arms=seal['arms']
    for i,(obs,gam,code) in enumerate(vectors()):
        obj=OBJECTS[i]
        panel=group(i)
        original=read_npz(OUTPUT/f'{obj}_C0.npz',['open0'])['open0']
        W=Whitening(original,code,gam)
        s,draw,as_built,true_gamma=h[i]
        assert s.shape==(12,12) and draw.shape==(8,3,3)
        np.testing.assert_allclose(loads(code,ron=2.,loss=2.,tolerance=draw),true_gamma,atol=1.e-12,rtol=1.e-12)
        assert draw.min()>=.995 and draw.max()<=1.005
        exact=load(s,ACTIVE[4],true_gamma)[0]
        np.testing.assert_allclose(exact,as_built,atol=1.e-12,rtol=1.e-12)
        clean=load(s,ACTIVE[4],gam)[0]
        sensor=real(as_built-clean)/sigma0
        thermal=real(obs-as_built)/sigma0
        xi=(draw-1.).ravel()/STD
        true_map=response_matrix(s,code,gam)*STD/sigma0
        actual_linear=true_map@xi
        frozen_linear=W.map@xi
        rel=lambda err:rms(err)/rms(sensor)
        diff0=frozen_linear-actual_linear
        diff1=actual_linear-sensor
        total=frozen_linear-sensor
        physical.append(dict(object_id=obj,panel=panel,actual_rms=rms(sensor),thermal_rms=rms(thermal),
                 true_linear_rms=rms(actual_linear),frozen_linear_rms=rms(frozen_linear),white_rms=rms(W.apply(sensor)),
                 remaining_fraction=rel(W.apply(sensor)),white_thermal_rms=rms(W.apply(thermal)),
                 nonlinearity=rel(diff1),anchor_change=rel(diff0),net_error=rel(total),
                 map_relative=np.linalg.norm(W.map-true_map)/np.linalg.norm(true_map),
                 s0_relative=np.linalg.norm(original-s)/np.linalg.norm(s),shift_closure=rms(total-diff0-diff1)))
        nominal=np.stack([real(x-clean)/sigma0 for x in mat['fit'][i]])
        observed=nominal-sensor-thermal
        corrected=W.apply(observed.T).T
        basis=W.map
        gram=np.eye(72)+basis.T@basis
        c=cho_factor(gram,lower=True)
        for j,arm in enumerate(arms):
            r=observed[j]
            q=-cho_solve(c,basis.T@r)
            posterior=basis@q
            weighted=rms(corrected[j])**2
            eliminated=rms(r+posterior)**2+np.dot(q,q)/400.
            assert abs(weighted-eliminated)<1.e-9
            scores.append(dict(object_id=obj,panel=panel,arm=arm,nominal_rms=rms(nominal[j]),raw_rms=rms(r),
                       white_rms=np.sqrt(weighted),eliminated_rms=np.sqrt(eliminated),downweighted_energy=rms(r)**2-weighted,
                       posterior_rms=rms(posterior),posterior_error=rel(posterior-sensor),
                       posterior_correlation=inner(posterior,sensor)/max(rms(posterior)*rms(sensor),1.e-20),
                       projected_material_error=rms(nominal[j])**2-rms(W.apply(nominal[j]))**2))
        for pair in [d for d in csv_rows('deltas.csv') if d['object_id']==obj]:
            tag=pair['contrast']
            j,k=(arms.index(p) for p in tag.split('-'))
            for name,op in [('raw',lambda v:v),('weighted',W.apply)]:
                left,right=op(nominal[j]),op(nominal[k])
                drift=op(sensor);noise=op(thermal)
                d=left-right
                object_term=rms(left)**2-rms(right)**2
                cross=-2*inner(d,drift);random=-2*inner(d,noise)
                value=rms(op(observed[j]))**2-rms(op(observed[k]))**2
                gap=value-object_term-cross-random
                assert abs(gap)<1.e-9
                if name=='raw':assert abs(value-float(pair['original_sse'])/400)<1.e-9
                closure.append(dict(object_id=obj,panel=panel,contrast=tag,metric=name,
                               nominal=object_term,switch=cross,noise=random,total=value,closure=gap))
        fields.append(np.stack((sensor,thermal,actual_linear,frozen_linear,W.apply(sensor))))
    save_csv(BASE/'hardware.csv',physical)
    save_csv(BASE/'training_waves.csv',scores)
    save_csv(BASE/'fit_split.csv',closure)
    save_npz(OUTPUT/'hardware.npz',dict(values=np.stack(fields),ids=OBJECTS,
                      terms=['sensor','thermal','true_linear','frozen_linear','white_sensor']))
    info=dict(elapsed_s=clock()-start,count=len(physical),max_closure=max(abs(r['closure']) for r in closure))
    for panel in ('replay','new'):
        info[panel]={k:float(np.median([r[k] for r in physical if r['panel']==panel])) for k in list(physical[0])[2:]}
    write_json(BASE/'hardware.json',as_json(info))
    print('HW',info)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
