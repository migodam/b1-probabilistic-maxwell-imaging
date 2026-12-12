"""Post hoc partition of the actual change into components seen strongly or weakly by the fit tangent."""
from grade import *
def run():
    meta,p,m=sealed()
    assert read_json(BASE/'verification.json')['count']==len(meta['rows'])
    w=read_npz(OUTPUT/'weak.npz')
    arms=meta['arms'];n=len(arms)
    ref=protected()
    raw=read_npz(DATA/'legal.npz',[KEY+'_raw'])[KEY+'_raw']
    scale=np.sqrt(2.)*HOLDOUT_SIGMA
    noise=np.sqrt(2.)*contract()['conditions'][KEY]['thermal_sigma']
    cases={
        'fit':(upper(m['fit']).reshape(6,n,-1),upper(raw).reshape(6,-1),noise),
        'h1':(p['h1'].reshape(6,n,-1),ref['h1_raw'].reshape(6,-1),scale),
        'h2':(upper(p['h2']).reshape(6,n,-1),upper(ref['h2_raw']).reshape(6,-1),scale)}
    source={(r['object_id'],r['contrast'],r['group']):r for r in csv_rows('components.csv')}
    rows=[]
    for i,obj in enumerate(IDS):
        for j,tag in enumerate(w['tags']):
            a,b=tag.split('-')
            for g,(prediction,measurement,sig) in cases.items():
                r=source[obj,tag,g]
                left=prediction[i,arms.index(a)]/sig;right=prediction[i,arms.index(b)]/sig
                target=measurement[i]/sig
                den=rms(left-target)+rms(right-target)
                reference=(left+right-2.*target)/den
                visible,weak=w[g][i,j]/sig
                remainder=left-right-visible-weak
                von=inner(visible,reference);voff=inner(weak,reference);nl=inner(remainder,reference)
                delta=rms(left-target)-rms(right-target)
                assert abs(delta-von-voff-nl)<1.e-10
                assert abs(von+voff-float(r['detail']))<1.e-9
                rows.append(dict(object_id=obj,contrast=tag,group=g,visible=von,weak=voff,nonlinear=nl,delta=delta,
                                 visible_rms=rms(visible),weak_rms=rms(weak),nonlinear_rms=rms(remainder),
                                 closure=delta-von-voff-nl))
    save_csv(BASE/'weak_components.csv',rows)
    print(len(rows),'weak/visible decompositions, max closure',max(abs(r['closure']) for r in rows))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
