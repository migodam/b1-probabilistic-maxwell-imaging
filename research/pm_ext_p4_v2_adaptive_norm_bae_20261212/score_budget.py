"""Offline score for the fixed-resolution diagnostic and the independent four-event test."""
import score_images as si
from score_pass import *
ARMS=[('base','heat')]+[(t,a) for t in ('base','auto') for a in ('cool','mid','fixed23')]
def run(new):
    j=OUT/'four' if new else OUT
    si.ROWS=j/'image'
    tag='four' if new else 'budget'
    ids=range(300,306) if new else range(36)
    close(tag,[loc(f'c{i:03d}',m,a) for i in ids for m,a in ARMS])
    des=arrays(OUT/'legal/design12.npz');g=des['gamma']
    if not new:
        labs={int(r['i']):r for r in json.load((OUT/'codes/offline/labels.json').open())}
    rows=[];raw=[];decisions=[];groups=defaultdict(list)
    for i in ids:
        key=f'c{i:03d}';p=arrays(j/'legal'/(key+'.npz'))
        if new:
            t=f'u{i}';k=4;mode='new'
            d=arrays(j/'decisions'/(key+'.npz'));ref=arrays(j/'vault'/(t+'.npz'));label=arrays(j/'vault'/(key+'.npz'))
            assert ref['cost'][3]<1e-5
            exact(move(ref['x_fine'],12),ref['x_projected'])
            exact(p['y'],arrays(j/'observed'/(key+'.npz'))['y'])
            exact(p['y'],arrays(j/'packets'/(t+'_coded.npz'))['y']+label['delta'])
            exact(p['gamma'],d['gamma'])
            base=des['codes'];act=label['code'];hat=d['code']
            pos=(act!=base).any(axis=1);found=(hat!=base).any(axis=1)
            assert int(pos.sum())==k and np.array_equal(found,d['decision'])
            right=(hat==act).all(axis=1)
            decisions.append(dict(key=key,target=t,threshold=float(d['threshold']),tp=int(sum(pos&found)),fp=int(sum(~pos&found)),
                    exact=int(sum(pos&right)),correct_all=int(right.all()),detector_s=float(d['detector_s']),
                    generation_s=float(ref['wall']),generation_defect=float(ref['cost'][3])))
        else:
            r=labs[i];k=int(r['k']);mode=r['mode'];t=r['target'];ref=vault(12,t)
            if mode=='thermal':ref=exact_thermal(ref,g)
        alert=not np.array_equal(p['gamma'],g[:4])
        assert np.all(p['weights']==1)
        if new:assert alert==bool(found.any())
        a={};trigger={}
        for m,u in ARMS:
            z=arrays(loc(key,m,u))
            b,_=eval_item(key,12,t,'coded',m,u,ref,g)
            src=p['gamma'] if m=='auto' else g[:4]
            cy=np.stack([selected(s,w)[:,ACTIVE,:] for s,w in zip(z['S'],src)])
            rms=np.sqrt(sq(upper_triangle(cy-p['y']))/2)/float(p['sigma'])
            exact(b['train_sigma'],rms,3e-6)
            if u=='mid':trigger[m]=bool(rms>np.sqrt(chi2.isf(.001,1920)/1920))
            if u=='fixed23':
                assert z['x'].shape==(23,)*3 and bool(z['discrepancy'])==trigger[m]
                b['cumulative']=a[m,'mid']['cumulative']+b['fit']+b['prediction']
                if not new and trigger[m]:
                    q=arrays(loc(key,m,'adapt'))
                    for name in ('x','h1','h2'):np.testing.assert_array_equal(z[name],q[name])
                if z['saved']:b['marginal']=0.
            a[m,u]=b
        pattern='T'+str(int(trigger['base']))+str(int(trigger['auto']))
        context=dict(mode=mode,k=k,alert=int(alert),pattern=pattern)
        for b in a.values():raw.append(dict(**context,**b))
        pick=lambda on:'fixed23' if on else 'mid'
        for method,(m,u) in dict(heat=('base','heat'),mid=('base','mid'),correct=('auto','mid'),
                plain23=('base','fixed23'),correct23=('auto','fixed23'),
                nominal_gate=('base',pick(trigger['base'])),gate=('auto',pick(trigger['auto'])),
                alert_gate=('auto',pick(alert or trigger['auto']))).items():
            row={**a[m,u],**context,'route':method}
            rows.append(row);groups[mode,k,method].append(row)
    csvout(tag+'_endpoints',raw);csvout(tag+'_choices',rows)
    if new:csvout('four_detector',decisions)
    csvout(tag+'_summary',group(rows,['mode','k','route'],[*MEAS,'latent_rel','train_sigma','cumulative']))
    pairs=[];details=[]
    for mode,k in sorted(set((s,t) for s,t,v in groups)):
        for l,r in [('heat','alert_gate'),('plain23','correct23'),('gate','alert_gate'),('nominal_gate','alert_gate'),
                    ('heat','gate'),('heat','correct'),('mid','correct'),('correct','correct23'),('heat','correct23')]:
            left=sorted(groups[mode,k,l],key=lambda a:a['target'])
            right=sorted(groups[mode,k,r],key=lambda a:a['target'])
            assert len(left)==len(right)==6
            head=dict(mode=mode,k=k,reference=l,candidate=r)
            pairs.append({**head,**risk(left,right)})
            for a,b in zip(left,right):
                ch={m:(a[m]-b[m])*(-1 if m=='iou_30' else 1) for m in MEAS[:4]}
                details.append(dict(**head,key=b['key'],target=b['target'],pattern=b['pattern'],**ch,
                    triple=int(all(ch[m]>0 for m in MEAS[:3])),joint4=int(all(z>0 for z in ch.values()))))
    csvout(tag+'_pairs',pairs);csvout(tag+'_gains',details)
    for l,r in sorted(set((q['reference'],q['candidate']) for q in details)):
        block=[q for q in details if q['reference']==l and q['candidate']==r and q['k']>0]
        print(tag,l,r,[(sum(v[m]>0 for v in block),sum(v[m]==0 for v in block)) for m in MEAS[:4]],
              'joint',sum(v['joint4'] for v in block))
    if new:print('new detection',decisions)
if __name__=='__main__':
    for task in sys.argv[1:] or ['old','new']:
        assert task in ('old','new')
        run(task=='new')
