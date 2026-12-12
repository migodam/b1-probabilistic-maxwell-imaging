"""Prospective discrepancy test, budget control, raw-wave verification and nested comparisons."""
from score_images import *
from check import exact,selected,ACTIVE
from scipy.stats import chi2
from collections import defaultdict
def inspect(key,n,v,m,a):
    q=arrays(loc(key,m,a));p=arrays(loc(key,m,'mid'))
    d=1920 if v=='coded' else 1088
    y=arrays(OUT/'legal'/(key+'.npz'))
    nom=arrays(OUT/'legal'/f'design{n}.npz')['gamma']
    g=nom[:4] if m=='base' else y['gamma']
    cut=np.sqrt(chi2.isf(.001,d)/d)
    exact(cut,q['cutoff'])
    def train(z):
        pred=z['S'][:,:16] if v=='ideal' else np.stack([selected(s,G)[:,ACTIVE,:] for s,G in zip(z['S'],g)])
        val=np.sqrt(sq(upper_triangle(y['y']-pred))/2)/float(y['sigma'])
        exact(float(z['train_rms']),val,3e-6)
        return val
    t0=train(p);t=train(q);on=bool(q['trigger'])
    assert on==(t0>cut)
    mid=3*n//2;k=int(np.ceil(mid*2**(1/3))) if on and a=='adapt' else mid
    assert q['x'].shape==(k,)*3
    prev=arrays(loc(key,m,'cool'))
    h1=np.stack([selected(s,G)[:,16:,:] for s,G in zip(q['S'],nom[:4])])
    h2=selected(q['S5'],nom[4])[:,ACTIVE,:]
    exact(h1,q['h1']);exact(h2,q['h2'])
    if not on:
        for u in ('x','S','h1','h2','trace'):np.testing.assert_array_equal(p[u],q[u])
    if p['reused']:
        b=arrays(loc(key,'base',a))
        for u in ('x','S','h1','h2','trace'):np.testing.assert_array_equal(q[u],b[u])
    assert bool(q['saved'])==bool(p['reused'] or not on)
    extra=float(q['wall']+q['prediction_wall']) if on else 0.
    return q,nom,dict(trigger=int(on),m=k,source_train=t0,train_sigma=t,cutoff=cut,
        extra_wall=extra,extra_evals=len(q['trace']) if on else 0,
        marginal=0. if q['saved'] else extra,extra_rhs=0 if q['saved'] else int(q['cost'][2]+q['prediction_cost'][2]),
        cumulative=float(prev['wall']+p['wall']+p['prediction_wall'])+extra,
        source_reused=int(p['reused']),pass_stop=str(q['stops'][-1]) if on else 'skip',
        extra_setup=0. if q['saved'] else float(q['setup']),extra_cpu=0. if q['saved'] else float(q['cpu']))
def val(r):return {k:float(r[k]) for k in MEAS}|dict(target=r['target'])
def paired(a,b):
    x={z['target']:val(z) for z in a};y={z['target']:val(z) for z in b}
    assert set(x)==set(y)==set(TARGETS)
    return risk([x[t] for t in TARGETS],[y[t] for t in TARGETS])
def run(src):
    rows=[];pairs=[];tasks=[]
    if src=='A':
        for n in (12,16):
            for j,t in enumerate(TARGETS):
                for v in METHOD:
                    for a in ('adapt','repeat'):tasks.append((f'n{n}_{j}_{v}',n,t,v,'base',a))
    else:
        for i in (range(36) if src=='C' else range(100,112)):
            r=f'c{i:03d}' if src=='C' else f'z{i}'
            for m in ('base','auto'):tasks.append((r,12,r,'coded',m,'adapt'))
    close('refine_'+src,[loc(key,m,a) for key,n,t,v,m,a in tasks])
    if src=='C':
        labels={f"c{r['i']:03d}":r for r in json.load((OUT/'codes/offline/labels.json').open())}
    for key,n,t,v,m,a in tasks:
        q,g,c=inspect(key,n,v,m,a)
        if src=='Z':
            ref=arrays(OUT/'null_ref'/(key+'.npz'));x=ref['x']
            def rel(k):return np.linalg.norm(move(q['x'],k)-move(x,k))/np.linalg.norm(move(x,k))
            rows.append(dict(target=key,method=m,rel_l2=rel(12),rel18=rel(18),
                h1_mse=sq(q['h1']-ref['h1']),h2_mse=sq(upper_triangle(q['h2']-ref['h2'])),**c))
        else:
            lab=labels[key] if src=='C' else {}
            t=lab.get('target',t);ref=vault(n,t)
            if lab.get('mode')=='thermal':ref=exact_thermal(ref,g)
            z,_=eval_item(key,n,t,v,m,a,ref,g)
            rows.append({**lab,**z,**c})
    csvout('refine_'+src,rows)
    if src=='A':
        hist=read(RESULTS/'fixed.csv');prior=read(RESULTS/'images.csv')
        for n in (12,16):
            for v in METHOD:
                def group1(rr):return [p for p in rr if int(p['n'])==n and p['view']==v]
                refs={'x':[z for z in group1(hist) if z['readout']=='original' and z['arm']=='x'],
                     'mid':[z for z in group1(prior) if z['arm']=='mid'],
                     'repeat':[z for z in group1(rows) if z['arm']=='repeat']}
                end=[z for z in group1(rows) if z['arm']=='adapt']
                for b,vals in refs.items():pairs.append(dict(n=n,view=v,ref=b,**paired(vals,end)))
        keys1=['n','view','arm']
    elif src=='C':
        hist=read(RESULTS/'faults.csv')
        for mode in ('parent','thermal'):
            for k in range(5 if mode=='parent' else 1):
                def group1(rr):return [p for p in rr if int(p['k'])==k and p['mode']==mode]
                refs={'heat':[p for p in group1(hist) if p['arm']=='heat'],
                    'auto_mid':[p for p in group1(hist) if p['arm']=='mid' and p['method']=='auto'],
                    'base_adapt':[p for p in group1(rows) if p['method']=='base']}
                end=[p for p in group1(rows) if p['method']=='auto']
                for b,vals in refs.items():pairs.append(dict(mode=mode,k=k,ref=b,**paired(vals,end)))
        keys1=['mode','k','method']
    else:
        base=read(RESULTS/'thermal.csv')
        for k in ('rel_l2','rel18','h1_mse','h2_mse'):
            def agg(r,m):return np.mean([float(p[k])**(1 if 'mse' in k else 2) for p in r if p['method']==m])
            a,b,c=agg(base,'base'),agg(rows,'base'),agg(rows,'auto')
            pairs.append(dict(quantity=k,mid_risk=a,refined_risk=b,automatic_risk=c,base_eff=a/c,detector_eff=b/c))
        csvout('refine_Z_eff',pairs)
    if src!='Z':
        summary=group(rows,keys1,[*MEAS,'latent_rel','trigger','source_train','train_sigma','cumulative','extra_wall'])
        for r in summary:
            r['trigger_count']=sum(p['trigger'] for p in rows if all(r[k]==p[k] for k in keys1))
        csvout('refine_'+src+'_summary',summary)
        csvout('refine_'+src+'_pairs',pairs)
    print(src,len(rows),'predictions',sum(r['trigger'] for r in rows),'triggered',round(sum(r['marginal'] for r in rows),3),'extra s')
if __name__=='__main__':
    for src in sys.argv[1:] or ('A','Z','C'):run(src)

