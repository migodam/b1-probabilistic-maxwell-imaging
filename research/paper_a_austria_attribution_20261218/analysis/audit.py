"""For each run family, freeze the training-only comparison, then evaluate offline."""
from family import *
from cross_haar import IDs,labels
from study import subj
import itertools
def table(name,rows):
    with (home/'data'/f'{name}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def traces(tag):
    with (home/'data'/('family_trace_'+tag+'.csv')).open() as f:return list(csv.DictReader(f))
def inputs(a,method):
    row=next(r for r in read('long_choices') if r['which']=='last' and int(r['a'])==a and r['method']==method)
    k=row['point'];v=load(W/'sealed'/(k+'.npz'));q=load(W/'predictions'/(k+'.npz'))
    assert np.array_equal(q['x'],v['x'])
    return v['x'],np.concatenate([v['T'],q['T'][None]]),np.concatenate([v['blank'],q['blank'][None]])
def score(a,x,T,b):
    from long_score import old,metrics
    z=old.ar.source(*subj[a]);y=z[1];X=x.reshape(20,20,20)
    assert 0<=x.min()<=x.max()<=12 and T.shape==b.shape==(7,18,16)
    rr=old.shape(X,y,a in [0,2]);rr.update(old.ar.held(T,b,z))
    if a in (2,0):rr.update(metrics(X,austria=True,half_threshold=4.))
    return rr
def check_train(a,x,T,b):
    O,_=training(a);den,_,nu,E,_=powers(O,b[:6])
    return norm(T[:6,:16]-O)/den,norm(pack(T[:6,:16]-O)/np.sqrt(6*E[:,None]))**2
def readfam(tag):
    z=load(scratch/f'{tag}.npz');q=load(scratch/f'{tag}_forecast.npz')
    v=json.loads(str(z['meta']))
    assert np.array_equal(q['x'],z['x']) and np.max(abs(z['x']-shape(z['p'])))<1e-10
    T=np.concatenate([z['T'],q['T'][None]]);b=np.concatenate([z['blank'],q['blank'][None]])
    assert max(q['err'],v['err'])<1.e-7
    a=v['a'];history=traces(tag)
    raw,phi=check_train(a,z['x'],T,b)
    assert abs(raw-v['raw'])<1e-10 and abs(phi-v['phi'])<1e-10
    assert v['ix']==int(min(history,key=lambda r:float(r['phi']))['trial'])
    assert len(history)==v['tries']+1 and max(float(r['err']) for r in history)<1.e-7
    if v['model'].endswith('solid'):assert v['core_fill']==1.0
    v['fit_s']=v.pop('wall')
    v.update(label=labels[a],err7=float(q['err']),time7=float(q['wall']),cpu7=float(q['cpu']),
        start_phi=float(history[0]['phi']),start_fill=float(history[0]['core_fill']),
        start_chi=float(history[0]['chi']),start_raw=float(history[0]['raw']),
        core_radius=v['outer']*v['core_fraction'],center_chi=v['core_fill']*v['chi'])
    return v,z['x'],T,b
def family():
    a0=[2,0];modes=['free','solid','highfree','highsolid']
    entries=[readfam(f'{a}_{m}') for a in a0 for m in modes];rows=[]
    for a in a0:
        for suffix in ['free','solid']:
            records=[v for v,*_ in entries if v['a']==a and v['model'].endswith(suffix)]
            assert len(records)==2
            best=min(records,key=lambda r:r['phi'])
            for v in records:
                v['selected']=int(v is best);v['both_fit_time']=sum(t['fit_s'] for t in records)
                v['both_check_time']=sum(t['time7'] for t in records)
            assert traces(f'{a}_free')[0]['chi']==traces(f'{a}_solid')[0]['chi']
            assert traces(f'{a}_free')[0]['core_fill']=='1.0'
            assert abs(records[0]['start_phi']-float(traces(f'{a}_solid')[0]['phi']))<1.e-8
    table('family_sealed',[v for v,*_ in entries])
    for v,x,T,b in entries:
        a=v['a'];ss=score(a,x,T,b);assert not (set(v)&set(ss));rows.append({**v,**ss})
        print(a,v['model'],v['selected'],round(v['phi'],8),*[round(rows[-1][k],6) for k in ['fine_rel','fine_iou','H1','H2','topo_bore','topo_bore_half','topo_neck_voxels','topo_neck_voxels_half']])
    for a in a0:
        for method in ['VPD','Joint','CIE','CIE_LM']:
            x,T,b=inputs(a,method);raw,phi=check_train(a,x,T,b)
            vals=score(a,x,T,b)
            prev=next(u for u in read('long_results') if u['which']=='last' and int(u['a'])==a and u['method']==method)
            assert all(abs(float(prev[k])-vals[k])<1.e-10 for k in ('fine_rel','fine_iou','H1','H2','topo_bore','topo_bore_half'))
            rows.append(dict(a=a,label=labels[a],model=method,phi=phi,raw=raw,**vals))
    table('family_results',rows)
def step():
    modes=['all','PCGrad','balance','strataNorm'];recs=[]
    for a,m in itertools.product(IDs,modes):
        z=load(scratch.parent/'step'/f'{a}_{m}.npz');v=json.loads(str(z['meta']))
        x,T,b=[z[k] for k in ('x','T','blank')]
        raw,phi=check_train(a,x,T,b)
        assert v['method']==m and v['a']==a and v['err']<1.e-7
        assert abs(raw-v['raw'])<1.e-10 and abs(phi-v['phi'])<1.e-10
        assert v['accepted']==int(raw<v['raw0'] and phi<v['phi0'] and v['trial']<24)
        recs.append((v,x,T,b))
    table('step_sealed',[v for v,*_ in recs])
    rows=[];summary=[]
    for v,x,T,b in recs:
        a=v['a'];initial=score(a,*inputs(a,'VPD'));final=score(a,x,T,b)
        metrics=['fine_rel','fine_iou','fine_inside','fine_background','H1','H2','H1_raw','H2_raw','S','S_raw',
          'topo_bore','topo_bore_half','wall_minus_hole','volume_mm3']
        row=dict(**v,label=labels[a])
        for k in metrics:
            if k not in initial:continue
            row[k+'_base']=initial[k];row[k+'_trial']=final[k]
            row[k]=final[k] if v['accepted'] else initial[k]
            row[k+'_gain']=initial[k]-row[k] if k!='fine_iou' else row[k]-initial[k]
        rows.append(row)
    table('step_results',rows)
    for m in modes:
        z=[r for r in rows if r['a'] and r['method']==m]
        assert len(z)==7
        item=dict(method=m,accepted=sum(r['accepted'] for r in z),
             step_time=sum(r['seconds'] for r in z),raw_better=sum(r['raw']<r['raw0'] for r in z),
             phi_better=sum(r['phi']<r['phi0'] for r in z))
        for k in ['fine_rel','fine_iou','H1','H2','H2_raw']:
            w=np.array([r[k+'_gain'] for r in z]);u=np.array([r[k+'_base']-r[k+'_trial'] for r in z])
            if k=='fine_iou':u=-u
            for key,d in [(k,w),(k+'_pre',u)]:
                item[key+'_wins']=int(sum(d>1.e-10));item[key+'_losses']=int(sum(d< -1.e-10))
                item[key+'_median']=np.median(d);item[key+'_mean']=np.mean(d)
        summary.append(item)
    table('step_summary',summary)
if __name__=='__main__':
    tic=time.perf_counter()
    if sys.argv[1]=='family':family()
    elif sys.argv[1]=='step':step()
    print('Time (s)',time.perf_counter()-tic)
