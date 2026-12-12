"""Numerical separation for all 2×2 contrasts including the paired interaction."""
from run import *
from grade import sealed,protected
def verify():
    rec=read_json(SUB/'seal.json')
    assert rec['prediction_seal'] and read_json(FOLDER/'summary.json')['at_epoch_s']>=rec['forecast_epoch_s']
    meta,p,m=sealed()
    ref=protected()
    a=read_npz(SUB/'predictions.npz')
    altd=read_npz(SUB/'double.npz')
    alt=read_npz(OUTPUT/'double.npz')
    rows=[]
    scale=np.sqrt(2.)*HOLDOUT_SIGMA
    lookup={(q['object_id'],q['contrast']):q for q in csv.DictReader((FOLDER/'contrasts.csv').open())}
    it={q['object_id']:q for q in csv.DictReader((FOLDER/'interaction.csv').open())}
    for i,obj in enumerate(OBJECTS):
        for measure in ('h1','h2'):
            pick=upper if measure=='h2' else np.asarray
            target=pick(ref[measure+'_raw'][i]).ravel()/scale
            score={}
            for k in ('C0','B','D','N','L'):
                if k=='L':
                    y=pick(a[measure][i]).ravel()/scale
                    check=altd[measure][i].ravel()/scale
                else:
                    j=meta['arms'].index(k)
                    y=pick(p[measure][i,j]).ravel()/scale
                    check=alt[measure][i,j].ravel()/scale
                score[k]=np.array([rms(y-target),rms(check-target),rms(y-check)])
            for tag in ('L-C0','N-L','B-D','B-N','D-L','I'):
                left,right=(('B','L'),('D','N')) if tag=='I' else tuple((k,) for k in tag.split('-'))
                baseline,itest,unc=sum(score[k] for k in left)-sum(score[k] for k in right)
                estimate=sum(score[k][2] for k in left+right)
                report=float(it[obj][measure] if tag=='I' else lookup[obj,tag][measure])
                assert abs(report-baseline)<1.e-10
                assert abs(itest-baseline)<=estimate+1.e-10
                rows.append(dict(object_id=obj,group=measure,contrast=tag,value=baseline,alternate=itest,
                          bound=estimate,ratio=abs(baseline)/max(estimate,1.e-30),same_sign=np.sign(baseline)==np.sign(itest)))
    save_csv(FOLDER/'separation.csv',rows)
    print('NUMERICAL',sum(int(r['same_sign']) for r in rows),len(rows),min(r['ratio'] for r in rows))
if __name__=='__main__':
    with threadpool_limits(limits=1):verify()
