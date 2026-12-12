"""Scoring process. Only read any corresponding target after the full design is sealed."""
from assess import *
from transfer import move
A_ARMS=('cool','mid','tilt','fine','lift')
C_ARMS=('cool','mid')
MEAS=('rel_l2','h1_sigma','h2_sigma','iou_30','volume_ratio','fine_rel_l2',
      'target_interior_rel_l2','target_support_rel_l2','background_rms','h1_clean_sigma','h2_clean_sigma')
ROWS=OUT/'image'
def loc(key,method,arm):
    return (OUT/'refine' if arm in ('adapt','repeat') else ROWS)/(key+'_'+method+'_'+arm+'.npz')
def close(tag,names):
    seal(names,tag,['x','S','S5','h1','h2','trace','wall','cost','prediction_cost'],['cost','prediction_cost'])
def risk(a,b,keys=MEAS):
    out={}
    for k in keys:
        x=np.array([r[k] for r in a]);z=np.array([r[k] for r in b])
        assert [r['target'] for r in a]==[r['target'] for r in b]
        d=(z-x)*(-1 if k=='iou_30' else 1)
        if k=='volume_ratio':d=abs(z-1)-abs(x-1)
        w,l=(d<0).sum(),(d>0).sum()
        out[k+'_wtl']=f'{w}/{len(d)-w-l}/{l}'
        out[k+'_change']=np.median(d);out[k+'_min']=d.min();out[k+'_max']=d.max()
        out[k+'_sign']=binomtest(w,l+w).pvalue if w+l else 1.
        if k in MEAS[:3]:out[k+'_eff']=np.sum(x**2)/np.sum(z**2)
    a1=np.array([[p[k] for k in MEAS[:3]] for p in a]);b1=np.array([[p[k] for k in MEAS[:3]] for p in b])
    out['triple']=int(np.all(b1<a1,axis=1).sum())
    out['triple_median']=int(np.all(np.median(b1,0)<np.median(a1,0)))
    out['joint4']=int(np.sum(np.all(b1<a1,axis=1)&np.array([p['iou_30']<q['iou_30'] for p,q in zip(a,b)])))
    return out
def exact_thermal(ref,nom):
    r=dict(ref);fine=ref['fine_s']
    for h,new in [('h1',np.stack([held_probe_response(s,g) for s,g in zip(fine[:4],nom[:4])])),
                  ('h2',coded(fine[4,:16,:16],nom[4]))]:
        r[h+'_70']=r[h+'_70']+(new-r[h+'_clean']);r[h+'_clean']=new
    return r
def check_waves(p,nom):
    for key,observed in [('h1',np.stack([held_probe_response(s,g) for s,g in zip(p['S'],nom[:4])])),
                         ('h2',coded(p['S5'][:16],nom[4]))]:
        np.testing.assert_allclose(p[key],observed,atol=1.e-11,rtol=1.e-11)
def eval_item(key,n,t,v,method,arm,ref,nom):
    p=arrays(loc(key,method,arm))
    check_waves(p,nom)
    z=p['x'];x=move(z,n)
    assert z.min()>=-1e-8 and z.max()<=5.500001 and abs(z.mean()-x.mean())<1.e-10
    trace=p['trace']
    for band in np.unique(trace[:,0]):
        a=trace[(trace[:,0]==band)&(trace[:,7]>0),3]
        assert np.all(np.diff(a)<=0)
    px=p if arm in ('cool','heat') else arrays(loc(key,method,'cool'))
    common=0 if arm in ('cool','heat') else float(px['wall'])
    metrics=material(x,ref)
    fine=ref['x_fine']
    up=move(z,len(fine))
    step=0.30
    metrics.update(latent_rel=np.linalg.norm(up-fine)/np.linalg.norm(fine),
                   latent_iou=np.sum((up>=step)&(fine>=step))/np.sum((up>=step)|(fine>=step)))
    out=dict(key=key,n=n,view=v,target=t,method=method,arm=arm,m=int(p['m']),unknowns=z.size,
        **metrics,**held(p['h1'],p['h2'],ref),
        train_sigma=float(p['train_rms']*p['scale']),max_defect=max(p['cost'][3],p['prediction_cost'][3]),
        reused=int(p['reused']),n_contact=int(p['n_contact']),setup=float(p['setup']),device=str(p['device']),
        evals=len(trace),accepted=int(trace[:,7].sum()-len(p['stops'])),stop='/'.join(p['stops']),
        gate_axes=int(np.sum(p.get('beta',np.zeros(1))>0)),gate_wall=float(p.get('gate_wall',0.)),
        fit=float(p['wall']),cpu=float(p['cpu']),prediction=float(p['prediction_wall']),
        cumulative=common+float(p['wall']+p['prediction_wall'])+float(p.get('gate_wall',0.)),
        marginal=0. if p['reused'] else float(p['wall']+p['prediction_wall'])+float(p.get('gate_wall',0.)),
        inner=float(p['inner_s']),gpu_field=float(p['cost'][4]),rhs=int(p['cost'][2]),peak=int(p['peak']))
    extra=None
    if 'coarse_h1' in p:
        extra={**out,**held(p['coarse_h1'],p['coarse_h2'],ref),'arm':'project','m':n,
               'prediction':p['coarse_cost'][0],'cumulative':common+float(p['wall'])+p['coarse_cost'][0],
               'marginal':p['coarse_cost'][0]}
    return out,extra
def summarize(prefix,rows,idx):
    csvout(prefix,rows)
    csvout(prefix+'_summary',group(rows,idx,list(MEAS)+['latent_rel','latent_iou','train_sigma','evals','fit','cumulative','n_contact','gate_axes']))
def scoreA():
    close('image_a',[loc(k,'base',a) for n in (12,16) for k in keys(n) for a in A_ARMS])
    rows=[];pair=[];coords=[]
    baselines=read(RESULTS/'fixed.csv')
    for n in (12,16):
        nom=arrays(OUT/'legal'/f'design{n}.npz')['gamma']
        for v in METHOD:
            def baseline(m):
                return [{k:float(r[k]) for k in MEAS}|{'target':r['target']} for r in baselines
                         if r['arm']==m and r['readout']=='original' and r['view']==v and int(r['n'])==n]
            current={'x':baseline('x'),'BAE':baseline('BAE'),'scalar':baseline('scalar')}
            for j,t in enumerate(TARGETS):
                key=f'n{n}_{j}_{v}';ref=vault(n,t)
                for a in A_ARMS:
                    p,q=eval_item(key,n,t,v,'base',a,ref,nom)
                    for row in [p,q] if q else [p]:
                        rows.append(row);current.setdefault(row['arm'],[]).append(row)
            for a in (*A_ARMS,'project'):
                for b in dict.fromkeys(('x','BAE','mid' if a!='mid' else 'cool')):
                    pair.append(dict(n=n,view=v,ref=b,arm=a,**risk(current[b],current[a])))
            names=list(current)
            med=np.array([[np.median([r[k] for r in current[a]]) for k in MEAS[:3]] for a in names])
            for i,a in enumerate(names):
                nd=~np.any(np.all(med<=med[i],axis=1)&np.any(med<med[i],axis=1))
                ok=(med[i,0]<=(.22 if v=='ideal' else .26) and np.all(med[i,1:]<med[0,1:]))
                coords.append(dict(n=n,view=v,arm=a,**dict(zip(MEAS[:3],med[i])),front=int(nd),pass_goal=int(ok)))
    summarize('images',rows,['n','view','arm'])
    csvout('apairs',pair);csvout('frontier',coords)
    print('A sealed and scored',len(rows))
def scoreC():
    ids=range(36)
    close('image_c',[loc(f'c{i:03d}',m,a) for i in ids for m in ('base','auto') for a in C_ARMS]+[loc(f'c{i:03d}','base','heat') for i in ids])
    labels=json.load((OUT/'codes/offline/labels.json').open())
    nom=arrays(OUT/'legal/design12.npz')['gamma']
    rows=[];pair=[]
    for lab in labels:
        i=lab['i'];t=lab['target'];key=f'c{i:03d}';ref=vault(12,t)
        if lab['mode']=='thermal':ref=exact_thermal(ref,nom)
        history,_=eval_item(key,12,t,'coded','base','heat',ref,nom)
        rows.append({**lab,**history})
        for a in C_ARMS:
            for m in ('base','auto'):
                row,_=eval_item(key,12,t,'coded',m,a,ref,nom)
                rows.append({**lab,**row})
                if row['reused']:
                    p=arrays(loc(key,'base',a));q=arrays(loc(key,'auto',a))
                    assert all(np.array_equal(p[k],q[k]) for k in ('x','S','S5','trace','h1','h2'))
    for mode in ('parent','thermal'):
        for k in range(5 if mode=='parent' else 1):
            for a in C_ARMS:
                v=[[r for r in rows if r['mode']==mode and r['k']==k and r['arm']==a and r['method']==m]
                   for m in ('base','auto')]
                assert all(len(w)==6 for w in v)
                pair.append(dict(mode=mode,k=k,arm=a,**risk(*v)))
            baseline=[r for r in rows if r['mode']==mode and r['k']==k and r['arm']=='heat']
            end=[r for r in rows if r['mode']==mode and r['k']==k and r['arm']=='mid' and r['method']=='auto']
            pair.append(dict(mode=mode,k=k,arm='system',**risk(baseline,end)))
    summarize('faults',rows,['mode','k','arm','method'])
    csvout('cpairs',pair)
    print('C sealed and scored',len(rows))
if __name__=='__main__':
    for k in sys.argv[1:] or ['A','C']:{'A':scoreA,'C':scoreC}[k]()

