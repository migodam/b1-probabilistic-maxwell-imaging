"""Independent checks for counts, denominators, raw waves, sign of comparisons, conservation."""
from pathlib import Path
from collections import Counter
import csv,json
import numpy as np
from score_b import read,write,OUT,RUN,CASES,METHODS,FIELDS
A=RUN.parent/'a'
def get(file):
    return read(OUT/f'{file}.csv')
def close(a,b):
    np.testing.assert_allclose(float(a),float(b),rtol=1.e-9,atol=1.e-10)
def network():
    obs=get('a_observations')
    assert len({r['id'] for r in obs})==len({r['token'] for r in obs})==176
    assert len(set(r['object'] for r in obs))==22
    assert all(n==8 for n in Counter(r['object'] for r in obs).values())
    scores=get('a_scores')
    assert len(scores)==1232
    result={(r['object'],r['method'],r['mode']):r for r in scores}
    assert len(result)==len(scores)
    cert=[r for r in scores if r['certified']]
    assert len(cert)==880 and all(r['certified']=='True' for r in cert)
    for r in scores:
        s,d=float(r['sample_pct']),float(r['dense_pct'])
        assert np.isfinite(d) and d+1e-11>=s
        assert int(r['pass5'])==(d<=5.)
        if r['x_pct']:close(r['x_pct'],max(float(r[f'x{i}']) for i in range(1,4)))
    for u in get('a_intervals'):
        r=result[u['object'],u['method'],u['mode']]
        close(u['grid'],r['dense_pct'])
        assert float(u['upper'])+1e-10>=float(u['grid'])
    for r in get('a_match'):
        for thresh in ('quarter','full'):
            assert int(r['hits_'+thresh])+int(r['missed_'+thresh])==int(r['actual'])
            assert int(r['hits_'+thresh])+int(r['extra_'+thresh])==int(r['estimated'])
    for r in get('a_scatter'):
        close(float(r['bias'])**2+float(r['scatter'])**2,float(r['total'])**2)
    for r in get('a_truth'):assert min(map(float,[r['min_q'],r['min_bg'],r['min_contrast']]))>0
    plus=[r for r in get('a_supplement') if r['method']=='plus']
    assert len(plus)==184
    assert all(float(r['upper'])+1e-9>=float(r['dense_pct']) for r in plus)
    assert sum(int(r['actual']) for r in plus)==155
    return dict(observations=len(obs),circuits=22,positive_real=len(cert),scores=len(scores),
        extra_evaluations=len(plus),additional_circuits=sum(r['panel']=='fresh' for r in plus))
def spatial():
    groups=get('b_scores')+get('cone_scores')
    wins=get('b_wins')+get('cone_wins')
    spectrum=get('b_parameters')+get('cone_parameters')
    pred=get('b_readout')
    assert len(groups)==len(pred)==48 and len(wins)==96
    def idx(arr,case,m):
        rows=[x for x in arr if x['case']==case and x['method']==m]
        assert len(rows)==1
        return rows[0]
    diffs=[];replay=[]
    for case in CASES:
        with np.load(RUN/'vault'/(case+'.npz')) as h:v=dict(h)
        for m in METHODS+('cone_JTV',):
            r=idx(groups,case,m)
            assert int(r['attempted_frequency_slots'])==104 and float(r['max_vie'])<3e-6
            base=RUN if m!='cone_JTV' else RUN/'cone'
            with np.load(base/'predictions'/f'{case}_{m}.npz') as h:z=dict(h)
            with np.load(RUN/'readout'/f'{case}_{m}.npz') as h:w=dict(h)
            row=dict(case=case,method=m)
            for g in ('h1','h2','h12'):
                def metric(arr):
                    u=arr-v[g+'_70']
                    if g=='h2':
                        i,j=np.triu_indices(4)
                        u=u[:,i,j]
                    assert u.size==int(r[g+'_count'])
                    return np.sqrt(np.mean(u.real**2+u.imag**2)/2)/float(v[g+'_sigma_70'])
                close(metric(z[g]),r[g+'_sigma'])
                if g!='h1':close(metric(w[g]),idx(pred,case,m)[g+'_sigma'])
                row[g+'_sigma']=metric(w['replay_'+g])
                diffs.append(abs(row[g+'_sigma']-metric(z[g])))
            replay.append(row)
            for j,f in enumerate(FIELDS):
                if 'theta' not in z:continue
                field=z['theta'][j]
                assert field.shape==(16,16,16)
                ref=v['theta16'][j];bg=16*(j==0)
                val=np.sqrt(np.sum((field-ref)**2)/np.sum((ref-bg)**2))
                k=idx([t for t in spectrum if t['field']==f],case,m)
                close(k['rel16'],val)
        for u in [v for v in wins if v['case']==case and v['rival']=='both']:
            method=u['method']
            kind={'multi_JTV':'two','cone_JTV':'cone'}.get(method,'fixed')
            check=[]
            for g in ['h1','h2']:
                def beats(x):
                    return all(idx(x,case,method)[g+'_sigma']<idx(x,case,k)[g+'_sigma'] for k in ('const','ind'))
                native=all(float(idx(groups,case,method)[g+'_sigma'])<float(idx(groups,case,k)[g+'_sigma']) for k in ('const','ind'))
                assert int(u[g])==native
                check.append(native)
                idx(replay,case,method)['wins_'+g]=int(beats(replay))
                idx(replay,case,method)['change_'+g]=int(native!=beats(replay))
            for field in FIELDS:
                take=[x for x in spectrum if x['model']==kind and x['field']==field]
                val=float(idx(take,case,method)['rel16'])
                check.append(all(val<float(idx(take,case,k)['rel16']) for k in ('const','ind')))
            assert int(u['joint'])==all(check)
    write('b_cpu_scores.csv',replay)
    return dict(phantoms=len(CASES),predictions=len(groups),one_frequency_replay_count=8*len(pred),
                attempts=sum(int(r['attempted_frequency_slots']) for r in groups),
                max_cpu_score_diff=float(max(diffs)),
                changed_cpu_comparisons=sum(q.get('change_'+g,0) for q in replay for g in ('h1','h2')))
def transfer():
    """Check the energy changes from split real components of the archived readouts."""
    groups=get('b_transfer')
    phys=get('b_transfer_physics')
    assert len(phys)==96 and len(groups)==192
    assert all(float(row['residual'])<3e-6 for row in phys)
    count=0
    rows={(r['case'],r['method'],r['group'],r['version']):r for r in groups}
    for case in CASES:
        with np.load(RUN/'vault'/(case+'.npz')) as archive:v=dict(archive)
        for m in METHODS+('cone_JTV',):
            root=RUN if m!='cone_JTV' else RUN/'cone'
            files={'native':root/'predictions'/f'{case}_{m}.npz',
                   **{mode:RUN/'transfer'/f'{case}_{m}_{mode}.npz' for mode in ('repeat','interface')}}
            loaded={}
            for label,src in files.items():
                with np.load(src) as z:loaded[label]={g:z[g] for g in ('h2','h12')}
            for g in ('h2','h12'):
                for version in ('70','clean'):
                    row=rows[case,m,g,version]
                    real={}
                    for label,archive in loaded.items():
                        delta=(archive[g]-v[g+'_'+version])/float(v[g+'_sigma_70'])
                        if g=='h2':
                            i,j=np.triu_indices(4)
                            delta=delta[:,i,j]
                        real[label]=np.r_[delta.real.flatten(),delta.imag.flatten()]
                        assert real[label].size==(480 if g=='h2' else 384)
                        close(np.sqrt(np.mean(real[label]**2)),row[label])
                    for tag,a,b in [('grid','native','repeat'),('plane','repeat','interface'),('both','native','interface')]:
                        step=real[b]-real[a]
                        close(np.sqrt(np.sum(real[b]**2)/np.sum(real[a]**2)),row[tag+'_ratio'])
                        close(2*np.mean(step*real[a]),row[tag+'_cross'])
                        close(np.mean(step**2),row[tag+'_energy'])
                        close(np.mean(real[b]**2-real[a]**2),row[tag+'_squared_change'])
                        count+=1
    return dict(solves=len(phys),groups=len(rows),decompositions=count)

def main():
    from supplement_checks import check_extra
    result=dict(network=network(),spatial=spatial(),extra=check_extra(),transfer=transfer())
    print(result)
    (OUT/'verified.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
