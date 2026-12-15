"""Offline assessment. Strict selection on training, no parameter fitting here."""
import json, sys, time
import numpy as np
from numpy.linalg import norm
from design import fld, IX, D
from cases import *
from objects3 import score
from scipy.stats import binomtest
tab=D/'tables'
def write(name,r):
    assert r,name
    fld.save_csv(tab/(name+'.csv'),r)
def labels(key,m):
    tag,b,c,r=key.split('_')
    return dict(group=pool(tag),instrument=tag,band=b,input=c,method=m,batch=int(r))
def read(key,m):
    p=fit(key,m)
    meta=json.loads(p.with_suffix('.json').read_text())
    q=dict(np.load(p))
    with np.load(FOLD/'replay'/p.name) as s:
        T=s['T']; info=json.loads(str(s['meta']))
        other=dict(replay_s=float(s['wall']),replay_setup_s=info['setup'],replay_pack_s=info['assembly'],replay_error=float(s['error'].max()),replay_peak_mb=info['gpu_mb'])
    clock=q['clock']; paid=clock[:,2]<=45
    sel=q['raw'][paid].argmin(0); r=np.arange(3)
    assert q['cap']==45 and (q['idx']==sel).all() and (np.diff(clock[:,2])>=0).all()
    np.testing.assert_array_equal(q['x'],q['states'][sel,r])
    np.testing.assert_array_equal(q['raw'][sel,r],q['train'])
    assert q['error'].max()<=1.e-7 and other['replay_error']<=1.e-7
    assert np.all(q['states'][0]==.025) and q['x'].min()>=0 and q['x'].max()<=12
    if m=='Probe':
        peaks=np.array([0.,.25,.5,1.,1.5,3.,6.,12.])
        assert np.array_equal(peaks[np.asarray(meta['scores']).min(1).argmax(1)],meta['peak'])
    budget=dict(**labels(key,m),device=meta['device'],torch=meta['torch'],cuda=meta['cuda'],numpy=meta['numpy'],python=meta['py'],
       wall_s=float(q['wall']),cap_s=float(q['cap']),setup_once_s=meta['setup'],save_s=meta['io'],gpu_mb=meta['gpu_mb'],
       process_peak_mib=meta['rss_mib'],stop=q['stop'][0],paid=int(paid.sum()),total=len(paid),final_stage=int(clock[paid][-1,0]),
       final_step=int(clock[paid][-1,1]),last_paid_s=clock[paid][-1,2],max_residual=q['error'].max(),**other)
    return T,q,meta,budget
def offline_signals(z,b,c,T):
    j=IX[b];ref=z['T'][j];blank=z['T0'][j];B=z['nom'][j]
    out={}
    for ch,w in [('H1',(slice(None,-1),slice(16,None))),('H2',(-1,slice(16)))]:
        hx=ref[w];empty=blank[w];noisy=z[b+ch]
        shift=empty-B[w] if c=='cal' else 0.
        p=T[w]+shift
        t=norm(hx-empty)
        out[ch]=norm(p-hx)/t
        out[ch+'_noisy']=norm(p-noisy)/norm(noisy-empty)
        out[ch+'_raw']=norm(T[w]-hx)/t
        out[ch+'_empty']=norm(B[w]-empty)/t
        out[ch+'_signal']=abs(fld.GAIN)*t
        total=norm(fld.cal(hx)) if ch=='H2' else norm(fld.GAIN*hx)
        out[ch+'_total']=abs(fld.GAIN)*norm(p-hx)/total
        out[ch+'_noise']=norm(hx-noisy)/t
    return out
def assess(g):
    tags=['yie'] if g=='YI' else ['twin'] if g=='E0' else ['y60'] if g=='Y60' else [s for s in TAGS if pool(s)==g]
    for tag in tags:
        for key in cases(tag):
            for m in arms(tag):
                p=fit(key,m)
                assert p.exists() and (FOLD/'replay'/p.name).exists(),p
    if g=='E' and not all(fit(k,m).is_file() for k in cases('twin') for m in arms('twin')):raise SystemExit('Paired baseline still running')
    rows=[];cost=[];pairs=[];predictions=[];physics=[];start=time.perf_counter()
    for tag in tags:
        for key in cases(tag):
            _,b,c,r=key.split('_');ix=IX[b];r=int(r);j=ix[:-1]
            with np.load(obs(key)) as packet:S=packet['S']
            for m in arms(tag):
                T,q,info,bud=read(key,m)
                cost.append(bud)
                for a in range(3):
                    i=r*3+a+1
                    with np.load(offline(tag,i)) as p:z=dict(p)
                    with np.load(FOLD/'offline'/(iid(tag,i)+'.npz')) as orig:
                        y=orig['x'];recipe=json.loads(str(orig['meta']))
                    x=q['x'][a].reshape((8,)*3)
                    U=z[b+'S'];B=fld.cal(z['T0'][j]);Z=fld.cal(z['nom'][j]);clean=fld.cal(z['T'][j])
                    expected=U-B+Z if c=='cal' else U
                    np.testing.assert_allclose(S[a],expected,atol=1.e-14,rtol=0.)
                    P=fld.cal(T[a,:-1])
                    train=norm(P-S[a])/norm(S[a]-Z)
                    np.testing.assert_allclose(train,q['train'][a],atol=3e-6,rtol=5e-6)
                    h=offline_signals(z,b,c,T[a])
                    result=score(x,y);result['peak_est']=result.pop('peak')
                    floor=result['floor']
                    np.testing.assert_allclose(result['fine_rel']**2,floor**2+(1.-floor**2)*result['rel']**2,atol=1.e-13)
                    valid=[result['fine_rel']<.5,result['fine_iou']>.50,h['H1']<.30,h['H2']<.30]
                    selected=int(q['idx'][a])
                    stage,step,when=q['clock'][selected]
                    pred=P+B-Z if c=='cal' else P
                    oid0=oid(tag,b,i)
                    row=dict(**labels(key,m),id=oid0,object=iid(tag,i),family=recipe['family'],epsilon=recipe['peak'],row=a,
                        peak=info['peak'][a] if m=='Probe' else 12 if m in ('VPD','Frozen') else 0,
                        joint=int(all(valid)),waves=int(all(valid[2:])),material=int(all(valid[:2])),
                        failed='+'.join(k for k,v in zip(['L2','IoU','H1','H2'],valid) if not v),
                        **result,**h,train=q['train'][a],train_check=train,training_clean=norm(pred-clean)/norm(clean-B),
                        training_total=norm(pred-clean)/norm(clean),training_empty=norm(B-Z)/norm(clean-B),
                        noise=norm(U-clean)/norm(clean-B),selected=selected,stage=int(stage),step=int(step),selection_s=when,
                        stop=bud['stop'],batch_wall_s=bud['wall_s'])
                    assert abs(row['noise']-.001)<1e-12 and abs(h['H1_noise']-.001)<1e-11 and abs(h['H2_noise']-.001)<1e-11
                    rows.append(row);predictions.append(x)
                    physics.append(dict(**labels(key,m),id=oid0,object=iid(tag,i),callback=selected,paid_time_s=when,
                       replay_difference=abs(train-q['train'][a]),error_identity=abs(result['fine_rel']**2-floor**2-(1.-floor**2)*result['rel']**2),
                       noise_error=abs(row['noise']-.001),H1_noise_error=abs(h['H1_noise']-.001),H2_noise_error=abs(h['H2_noise']-.001)))
    write(g+'_results',rows);write(g+'_costs',cost);write(g+'_replay_checks',physics)
    write(g+'_failures',[r for r in rows if not r['joint']] or [dict(note='No misses')])
    np.savez_compressed(FOLD/(g+'_images.npz'),x=np.array(predictions))
    summary=[]
    def pick(s,b,c,m):
        a=[r for r in rows if (r['instrument'],r['band'],r['input'],r['method'])==(s,b,c,m)]
        assert len(a)==6 and len({v['object'] for v in a})==6
        return a
    for tag in tags:
        for b in ['II','III']:
            for c in modes(tag):
                for m in arms(tag):
                    a=pick(tag,b,c,m)
                    same=[v for v in cost if (v['instrument'],v['band'],v['input'],v['method'])==(tag,b,c,m)]
                    assert len(same)==2
                    summary.append(dict(instrument=tag,band=b,input=c,method=m,n=6,**{j:sum(r[j] for r in a) for j in ['joint','waves','material']},
                        **{j:np.median([r[j] for r in a]) for j in ['fine_rel','fine_iou','H1','H2','fine_inside','fine_background','fine_volume','floor','train','training_clean','training_empty','H1_total','H2_total']},
                        choices=' '.join('%g'%r['peak'] for r in a) if m=='Probe' else '',
                        seconds=sum(z['wall_s'] for z in same),time_limits=sum(z['stop']=='timeout' for z in same)))
                    if m in ('VPD','Probe'):
                        for alt in arms(tag):
                            if alt==m:continue
                            other=pick(tag,b,c,alt)
                            assert all(v['object']==w['object'] for v,w in zip(a,other))
                            get=lambda key: np.array([u[key]-v[key] for u,v in zip(a,other)])
                            d=get('joint');plus=int((d>0).sum());minus=int((d<0).sum())
                            dif=get('fine_rel')
                            pairs.append(dict(instrument=tag,band=b,input=c,method=m,other=alt,win=plus,loss=minus,
                                tie=6-plus-minus,p_joint=binomtest(plus,plus+minus).pvalue if plus+minus else 1.,
                                L2_lower=int((dif<0).sum()),median_L2_change=np.median(dif),median_H2_change=np.median(get('H2'))))
    write(g+'_summary',summary);write(g+'_paired',pairs)
    print(g,len(rows),'wall',time.perf_counter()-start,flush=True)
if __name__=='__main__':
    for g in sys.argv[1:] or ['Y','E','H','Y60','E0','YI']:assess(g)
