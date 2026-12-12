"""Assess the six independent transfer cases only after all public-input fits."""
from score_pass import *
def run():
    sub=OUT/'fresh';g=arrays(OUT/'legal/design12.npz')['gamma']
    tasks=[]
    for i in range(200,206):
        for v in METHOD:
            key=f'u{i}_{v}';method='base';flags=0;det=0.
            if v=='coded':
                a=arrays(sub/'decisions'/(key+'.npz'))
                flags=int(a['decision'].sum());det=float(a['detector_s'])
                if flags:method='auto'
            tasks.append(dict(key=key,view=v,target=f'u{i}',method=method,flags=flags,detector_s=det))
    arms=('cool','mid','repeat','adapt')
    files=[sub/'image'/(d['key']+'_'+d['method']+'_'+m+'.npz') for d in tasks for m in arms]
    close('fresh',files)
    rows=[]
    for j,item in enumerate(tasks):
        label=arrays(sub/'vault'/(item['target']+'.npz'))
        assert label['cost'][3]<1.e-5
        exact(move(label['x_fine'],12),label['x_projected'])
        p=arrays(sub/'packets'/(item['key']+'.npz'))
        gamma=arrays(sub/'decisions'/(item['key']+'.npz'))['gamma'] if item['flags'] else g[:4]
        acc=0.;source=None
        for h,arm in enumerate(arms):
            z=arrays(files[4*j+h])
            check_waves(z,g)
            x=move(z['x'],12);truth=label['x_fine']
            x1=move(z['x'],24)
            predicted=(z['S'][:,:16] if item['view']=='ideal' else
                         np.stack([selected(s,t)[:,ACTIVE,:] for s,t in zip(z['S'],gamma)]))
            rms=np.sqrt(sq(upper_triangle(p['y']-predicted))/2)/float(p['sigma'])
            exact(rms,float(z['train_rms']*z['scale']),3.e-6)
            d=1088 if item['view']=='ideal' else 1920
            if arm=='mid':source=z;trigger=rms>np.sqrt(chi2.isf(.001,d)/d)
            if h>=2:
                assert trigger==bool(z['trigger'])
                if not trigger:
                    for k in ('h1','h2','x'):np.testing.assert_array_equal(source[k],z[k])
            wall=float(z['wall']+z['prediction_wall']) if not z.get('saved',False) else 0.
            out=dict(**item,arm=arm,n=12,m=len(z['x']),trigger=int(h>=2 and z['trigger']),
                **material(x,label),**held(z['h1'],z['h2'],label),
                latent_rel=np.linalg.norm(x1-truth)/np.linalg.norm(truth),
                train_sigma=rms,wall=wall,cumulative=acc+wall,device=str(z['device']),setup=float(z['setup']),
                generation_s=float(label['wall']),cpu=float(z['cpu']) if wall else 0.,
                rhs=int(z['cost'][2]+z['prediction_cost'][2]) if wall else 0,
                max_defect=max(z['cost'][3],z['prediction_cost'][3]),peak=int(z['peak']),
                evaluations=len(z['trace']) if wall else 0,stop='/'.join(z['stops']) if wall else 'skip')
            rows.append(out)
            if h<2:acc+=wall
    csvout('fresh',rows)
    summary=group(rows,['view','arm'],[*MEAS,'latent_rel','train_sigma','cumulative'])
    pairs=[]
    for v in METHOD:
        rr=lambda u:[z for z in rows if z['view']==v and z['arm']==u]
        for b in ('mid','repeat'):
            pairs.append(dict(view=v,ref=b,**risk(rr(b),rr('adapt'))))
        for r in summary:
            if r['view']==v:
                a=rr(r['arm'])
                r['triggered']=sum(p['trigger'] for p in a)
                r['alerts']=sum(p['flags'] for p in a)
                r['within_limit']=sum(p['rel_l2']<=(.22 if v=='ideal' else .26) for p in a)
    csvout('fresh_summary',summary);csvout('fresh_pairs',pairs)
    print('fresh independent objects',len(set(q['target'] for q in rows)),'saved estimates',len(rows))
if __name__=='__main__':run()
