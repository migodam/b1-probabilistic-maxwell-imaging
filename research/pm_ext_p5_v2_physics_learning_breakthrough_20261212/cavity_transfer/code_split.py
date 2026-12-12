"""Supplement after score release. Exact common-code and centered-code residual energy."""
from grade import *

def run():
    receipt,p,_=sealed()
    assert read_json(BASE/'summary.json')['score_epoch_s']>=receipt['forecast_at_epoch_s']
    truth=protected()
    sig=np.sqrt(2.)*HOLDOUT_SIGMA
    out=[];pairs=[]
    ii,jj=np.triu_indices(4)
    def analyze(w):
        err=w[:,ii,jj]/sig
        avg=err.mean(axis=0,keepdims=True)
        diff=err-avg
        common=float(np.mean(abs(avg)**2));spread=float(np.mean(abs(diff)**2))
        all=float(np.mean(abs(err)**2))
        assert abs(common+spread-all)<1.e-10
        return dict(total=all,common=common,centered=spread,share=common/max(all,1.e-30),
                    reflections=np.mean(abs(err[:,ii==jj])**2),
                    transmissions=np.mean(abs(err[:,ii!=jj])**2))
    for i,obj in enumerate(OBJECTS):
        for noise,key in [('noisy','h2_raw'),('clean','h2_clean')]:
            rows={}
            for j,arm in enumerate(receipt['arms']):
                item=analyze(p['h2'][i,j]-truth[key][i])
                rows[arm]=item
                out.append(dict(object_id=obj,panel=group(i),reference=noise,arm=arm,**item))
            for tag in receipt['lock']['comparisons']:
                a,b=[rows[z] for z in tag.split('-')]
                den=np.sqrt(a['total'])+np.sqrt(b['total'])
                diff={k:(a[k]-b[k])/den for k in ('total','common','centered')}
                assert abs(diff['common']+diff['centered']-diff['total'])<1.e-10
                pairs.append(dict(object_id=obj,panel=group(i),reference=noise,contrast=tag,**diff))
    # Difference of two shifts from the same C0, split into amplitude cost and signed alignment.
    shifts={(r['object_id'],r['contrast'],r['group']):r for r in csv_rows('signed.csv')}
    scores={(r['object_id'],r['arm']):r for r in csv_rows('scores.csv')}
    moves=[]
    for i,obj in enumerate(OBJECTS):
        for g in ('h1','h2'):
            b=shifts[obj,'B-C0',g]
            u=shifts[obj,'I-C0',g]
            den=float(scores[obj,'B'][g])+float(scores[obj,'I'][g])
            power,clean,noise=[(float(b[k])-float(u[k]))/den for k in ('shift_sq','clean_cross','noise_cross')]
            gap=float(shifts[obj,'B-I',g]['net'])
            assert abs(power+clean+noise-gap)<1.e-9
            moves.append(dict(object_id=obj,panel=group(i),band=g,total=gap,power=power,
                alignment=clean+noise,clean_alignment=clean,noise_alignment=noise,
                bmove=b['prediction_move'],imove=u['prediction_move']))
    save_csv(BASE/'direction.csv',moves)
    save_csv(BASE/'code_energy.csv',out)
    save_csv(BASE/'code_change.csv',pairs)
    print('Post-score H2 code decomposition',len(out),len(pairs))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
