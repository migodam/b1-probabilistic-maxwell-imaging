"""Recalculate all public arithmetic without IOP data, Colab or parent directories."""
import csv,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np

D=Path(__file__).resolve().parent
E=D/'evidence'
LABELS={'TwoCubes':('target-01',1.35),'CubeSpheres':('target-03',1.60)}
assertions=defaultdict(float)
def rows(name):
    with (E/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def one(table,**ids):
    selected=[r for r in table if all(r[k]==v for k,v in ids.items())]
    assert len(selected)==1,ids
    return selected[0]
def check(key,a,b,tol=1.e-8):
    error=abs(float(a)-float(b))
    assert error<tol,(key,a,b)
    assertions[key]=max(assertions[key],error)
def measures(x,target,rho,r,prefix=''):
    diff=x-target
    frac=target/rho
    binary=x>=.5
    shared=frac[binary].sum()
    den=binary.sum()+frac.sum()-shared
    check(prefix+'IoU',shared/den,r['iou_in_box'])
    check(prefix+'relative',np.linalg.norm(diff)/np.linalg.norm(target),r['real_contrast_relative_l2'])
    check(prefix+'RMS',np.sqrt(np.mean(diff**2)),r['real_permittivity_rmse'])
    inside=frac>=1-1e-12
    outside=frac<=1e-12
    if inside.any():
        check(prefix+'inside',np.sqrt(np.mean(diff[inside]**2)),r['inside_pure_real_permittivity_rmse'])
        check(prefix+'interior mean',1+np.mean(x[inside]),r['mean_real_permittivity_inside_pure'])
    if outside.any():
        check(prefix+'background',np.sqrt(np.mean(x[outside]**2)),r['outside_pure_real_permittivity_rms_over_air'])
    check(prefix+'size',binary.sum()*(160/24)**x.ndim,r['estimated_measure'])
def audit():
    pilot=rows('pilot')
    choice=json.loads((E/'choice.json').read_text())
    rates=np.array([[float(one(pilot,target=t,scale=str(c))['validate']) for t,_ in LABELS.values()]
                   for c in choice['grid']])
    assert np.array_equal(rates,np.asarray(choice['errors']))
    regret=(rates/rates.min(axis=0)).max(axis=1)
    okay=np.flatnonzero(regret<=1.03)
    expected=choice['grid'][okay[0] if len(okay) else np.argmin(regret)]
    assert expected==choice['scale']
    for r in pilot:
        check('PP validation replay',r['validate'],r['replay_validation'],1e-5)
        check('PP fit replay',r['fit'],r['replay_fit'],1e-5)
        assert float(r['replay_worst'])<=1e-5 and float(r['audit'])<130
    by_group=defaultdict(list)
    for r in rows('spectrum'):by_group[(r['target'],r['arm'],r['group'])].append(r)
    norm=np.linalg.norm
    points=rows('trace')
    final=rows('summary')
    instructions=rows('training')
    slices=rows('slices')
    history=rows('history')
    all_rows={(r['target'],r['arm']):r for r in final}
    assert len(all_rows)==len(final)==20 and len(slices)==60 and len(by_group)==100
    with np.load(E/'materials.npz',allow_pickle=False) as z:
        assert len(z.files)==40
        for rr in rows('native_path'):
            n,step=rr['target'],int(rr['step'])
            code=LABELS[n][0]
            v=z[code+'_native_path'][step]
            for key,field in (('v8','to_v8'),('native','to_first')):
                ref=z[code+'_old_'+key]
                check('history',np.linalg.norm(v-ref)/np.linalg.norm(ref),rr[field])
        for (name,arm),r in all_rows.items():
            code,rho=LABELS[name]
            x=z[f'{code}_second_{arm}']
            assert x.shape==(24,24,24) and x.min()>=0 and x.max()<=7 and np.isfinite(x).all()
            if r['cap']:assert x.max()<=float(r['cap'])+1e-6
            measures(x,z[code+'_ref'],rho,r)
            for i,axis in enumerate('xyz'):
                v=one(slices,target=name,arm=arm,axis=axis)
                k=int(np.floor((float(v['mm'])+80)*24/160.))
                measures(np.take(x,k,axis=i),z[code+f'_ref{i}'],rho,v,'slice ')
            check('peak',x.max(),r['peak'])
            check('mass',x.sum(),r['mass'])
            count=0
            for group,nf in {'cross_only':13,'in_pp':1,'in_tp':1,'out_pp':3,'out_tp':3}.items():
                band=by_group[(name,arm,group)]
                assert len(band)==nf and len({v['f_MHz'] for v in band})==nf
                n=np.array([float(v['n']) for v in band])
                err=np.array([float(v['rms']) for v in band])
                rel=np.array([float(v['rel']) for v in band])
                assert n.sum()==int(r[group+'_n'])
                count+=n.sum()
                check('pooled wave error',norm(err*np.sqrt(n))/norm(err/rel*np.sqrt(n)),r[group+'_rel'])
                check('pooled RMS',norm(err*np.sqrt(n))/np.sqrt(n.sum()),r[group+'_rms'])
            expected=45864 if name=='TwoCubes' else 45849
            assert count==expected and int(r['out_tp_n'])==6561
            chosen=one(points,target=name,arm=arm,final='True')
            check('independent TP readout',chosen['rel'],r['out_tp_rel'],1e-5)
            check('elapsed',chosen['wall'],r['best_s'])
            check('step',chosen['index'],r['accepted'])
            assert chosen['id']==r['selected']
            assert 0<float(r['best_s'])<210 and float(r['best_s'])<=float(r['wall'])
            assert max(float(r[k]) for k in ('train_max','readout_max'))<=1e-5
            stage=[e for e in instructions if e['target']==name and e['arm']==arm and e['n']=='24'
                   and e['substage']!='seed' and e['eligible']=='True']
            valid=[q for q in stage if q['accepted']=='True']
            assert all(float(q['wall'])<210. for q in stage)
            assert len(stage)==int(r['candidate_audits']) and len(valid)==1+int(r['accepted'])
            assert valid[-1]['id']==r['selected']
            assert min(stage,key=lambda q:float(q['objective']))['id']==r['selected']
            for e in stage:
                check('objective',float(e['prior'])+.5*float(e['fit'])**2,e['objective'])
            assert all(float(a['objective'])>float(b['objective']) for a,b in zip(valid,valid[1:]))
        for r in rows('proposal_effects'):
            t=LABELS[r['target']][0]
            a,b=(z[f'{t}_second_'+r[k]] for k in ('arm','reference'))
            check('material change',norm(a-b)/norm(b),r['final'])
            if r['reference'] not in ('Plain','NoCap'):assert float(r['start'])==0
    for q in points:assert float(q['wall'])<210. and float(q['resmax'])<=1e-5
    for row in rows('matched'):
        a,b=(one(points,target=row['target'],arm=row[k],phase='bounded',index=row['index']) for k in ('method','reference'))
        check('paired TP checkpoint',float(a['rel'])-float(b['rel']),row['delta_tp'])
        check('paired PP checkpoint',float(a['fit'])-float(b['fit']),row['delta_fit'])
    for row in rows('differences'):
        name=row['target'];ref=row['reference']
        a=all_rows[(name,row['method'])]
        b=(one(history,target=name,origin='V8',arm='dbim_continuation') if ref=='V8' else all_rows[name,ref])
        for key,v in row.items():
            if key in ('target','method','reference'):continue
            check('endpoint difference',float(a[key])-float(b[key]),v)
    fine=rows('fine48')
    assert len(fine)==12
    for r in fine:
        check('48 cubed base',r['rel24'],all_rows[(r['target'],r['arm'])]['out_tp_rel'])
        assert 0<=float(r['residual48'])<=1e-5
    by_dir=defaultdict(dict)
    for d in rows('directions'):
        key=(d['target'],d['arm'],d['kind'])
        by_dir[key][d['az'],d['polar']]=float(d['relative'])
    for q in rows('direction_pairs'):
        a,b=(by_dir[(q['target'],q[k],q['kind'])] for k in ('arm','reference'))
        assert set(a)==set(b) and len(a)==int(q['n'])
        assert sum(a[k]<b[k] for k in a)==int(q['lower'])
    for x in rows('instrument'):assert float(x['relative'])<1e-5
    for phase,manifest in json.loads((E/'provenance.json').read_text()).items():
        for filename,sha in manifest.items():
            if (D/filename).is_file():
                assert hashlib.sha256((D/filename).read_bytes()).hexdigest()==sha,filename
    with np.load(E/'eigenvalues.npz') as z:
        radii=rows('radii')
        assert len(radii)==2 and len(z.files)==12
        for record in radii:
            name=next(k for k,v in LABELS.items() if v[0]==record['target'])
            entry=all_rows[name,'Port-Cayley']
            assert entry['nonzero']==record['nonzero']
            assert entry['selected']==record['selected']
            for side in ['open','loaded']:
                for key in ['Born','CIE','DR_support']:
                    eig=z[record['target']+'_'+side+'_'+key]
                    assert np.isfinite(eig).all() and len(eig)==3*int(entry['nonzero'])
                    check('spectral radius',max(abs(eig)),record[side+'_rho_'+key])
                    assert np.sum(abs(eig)>1+1.e-10)==int(record[side+'_outside_'+key])
    records=rows('forward_summary')
    trajectories=defaultdict(list)
    def case(r):return (r['target'],r['source'],r['side'],r['method'])
    for q in rows('forward'):trajectories[case(q)].append(q)
    assert len(trajectories)==len(records)==36
    for r in records:
        label=case(r)
        h=trajectories[label]
        assert [int(v['step']) for v in h]==list(range(int(r['steps'])+1))
        for key in ('residual','current','pp_error','fit'):
            y=np.array([float(v[key]) for v in h])
            check('forward initial',y[0],1.)
            check('forward endpoint',y[-1],r[key])
            assert np.min(y)>=0 and np.isfinite(y).all()
            if key=='fit':continue
            first=np.flatnonzero(y<1.e-5)
            column='first_pp' if key=='pp_error' else 'first_'+key
            assert r[column]==(str(first[0]) if len(first) else '')
        if r['source']=='0':check('linked spectrum',one(radii,target=r['target'])[r['side']+'_rho_'+r['method']],r['rho'])
        else:assert r['rho']==''
        if r['stop']=='limit':assert int(r['steps'])==512
        else:assert r['stop']=='ceiling' and float(r['residual'])>=1.e8
    records=rows('clock')
    assert len(records)==20 and all(float(a['end'])<=float(b['start']) for a,b in zip(records,records[1:]))
    print('Checked',len(all_rows),'endpoints,',len(points),'checkpoints,',len(fine),'fine-grid predictions.')
    print(json.dumps(dict(assertions),indent=1,sort_keys=True))
if __name__=='__main__':audit()

