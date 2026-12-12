"""Independent volume check. Figure-based nominal fractions are not observed material truth."""
from pathlib import Path
import csv,json,numpy as np
here=Path(__file__).resolve().parent
D=here.parent/'fresnel_transfer'
J=here.parents[2]/'.artifacts'/here.parent.name/D.name
def main():
    result=[]
    for tag in ['forward','reverse']:
        for k in ['primary_sealed','all_sealed','clock_sealed']:
            assert json.loads((J/tag/(k+'.json')).read_text())
    for tag in ['forward','reverse']:
        with np.load(D/tag/'maps.npz') as archive:
            for row in csv.DictReader((D/tag/'summary.csv').open()):
                name=row['target'];arm=row['arm'];step=int(row['step'])
                label,eps={'TwoCubes':('target-01',2.35),'CubeSpheres':('target-03',2.60)}[name]
                p=J/tag/label/arm/f'step{step:02d}.npz'
                with np.load(p) as item:x=item['x']
                suf='' if row['selection']=='primary' else '_common'
                assert np.array_equal(x,archive[f'{name}_{arm}'+suf])
                t=archive[name+'_reference']
                a=t/(eps-1.)
                assert x.shape==t.shape==(24,24,24)
                fg=a>=(1.-1.e-12);air=a<=1.e-12
                est=(x>=.5).astype(float)
                d=(x-t)**2
                r=dict(contrast_rel_l2=np.sqrt(np.sum(d)/np.sum(t*t)),
                     iou=(a*est).sum()/np.sum(est+(1.-est)*a),
                     inside_epsilon_rmse=np.sqrt(d[fg].mean()),inside_epsilon_mean=x[fg].mean()+1.,
                     outside_epsilon_rms_over_air=np.sqrt((x[air]**2).mean()),
                     predicted_measure=est.sum()*(160./24.)**3,nominal_measure=a.sum()*(160./24.)**3)
                err=max(abs(float(row[k])-val)/max(1.,abs(val)) for k,val in r.items())
                assert err<1.e-11
                result.append(dict(instance=tag,target=name,arm=arm,mode=row['selection'],step=step,
                     nominal_epsilon=eps,nominal_figure=5 if name=='TwoCubes' else 7,max_scaled_difference=err,**r))
    assert len(result)==32
    with (here/'evidence/tp_material.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator='\n')
        w.writeheader();w.writerows(result)
    print(len(result),'Fresnel volumes',max(r['max_scaled_difference'] for r in result))
if __name__=='__main__':main()
