"""Score matched fresh controls and independently inspect decisions on the observed pilots."""
from score_images import *
def controls():
    rows=[];r=[]
    for path in sorted((OUT/'decisions').glob('n*.npz')):
        q=arrays(path)
        n=int(path.name[1:3]);j=int(path.name[4]);g=arrays(OUT/'legal'/f'design{n}.npz')['gamma']
        assert not np.any(q['decision'])
        np.testing.assert_array_equal(q['code'],arrays(OUT/'legal'/f'design{n}.npz')['codes'])
        np.testing.assert_allclose(g[:4],q['gamma'],rtol=0,atol=2.e-15)
        rows.append(dict(n=n,target=TARGETS[j],peak=q['score'].max(),threshold=float(q['threshold']),
                         flags=int(q['decision'].sum()),detector_s=float(q['detector_s'])))
    assert len(rows)==12
    csvout('array_decisions',rows)
    for path in sorted((OUT/'dev').glob('*.npz')):
        z=arrays(path)
        r.append(dict(condition=path.stem,rel=float(z['rel']),train_thermal=float(z['train_rms']*z.get('scale',1.)),
                 stops='/'.join(z['stops']),trials=len(z['trace']),max_defect=z['cost'][3],
                 device=str(z.get("device","NVIDIA L4")),wall=float(z['wall']),peak=int(z['peak'])))
    csvout('development',r)
def thermal():
    ids=range(100,112)
    close('new_null',[loc(f'z{i}',b,a) for i in ids for b in ('base','auto') for a in C_ARMS])
    rows=[];g=arrays(OUT/'legal/design12.npz')['gamma']
    for i in ids:
        name=f'z{i}'
        t=arrays(OUT/'null_ref'/(name+'.npz'));p=arrays(OUT/'null_y'/(name+'.npz'))
        d=arrays(OUT/'decisions'/(name+'.npz'))
        clean=np.stack([coded(s[:16],gi) for s,gi in zip(t['S'][:4],g[:4])])
        sigma=float(p['sigma'])
        std=np.sqrt(sq(upper_triangle(p['y']-clean))/2)/sigma
        x=t['x'];xt=move(x,12)
        for b in ('base','auto'):
            z=arrays(loc(name,b,'mid'));w=arrays(loc(name,b,'cool'))
            check_waves(z,g)
            assert z['x'].shape==x.shape
            rows.append(dict(target=name,method=b,decision=int(d['decision'].sum()),threshold=float(d['threshold']),
                peak_score=d['score'].max(),noise_rms=std,rel_l2=np.linalg.norm(xt-move(z['x'],12))/np.linalg.norm(xt),
                rel18=np.linalg.norm(x-z['x'])/np.linalg.norm(x),
                h1_mse=sq(z['h1']-t['h1']),h2_mse=sq(upper_triangle(z['h2']-t['h2'])),
                detector=float(d['detector_s']),wall=float(w['wall']+z['wall']+z['prediction_wall']),
                reused=int(z['reused']),defect=max(z['cost'][3],w['cost'][3],t['cost'][3])))
            if b=='auto' and not d['decision'].any():
                u=arrays(loc(name,'base','mid'))
                assert all(np.array_equal(u[k],z[k]) for k in ('x','h1','h2','trace'))
    csvout('thermal',rows)
    eff=[]
    for k in ('rel_l2','rel18','h1_mse','h2_mse'):
        a,b=[np.mean([r[k]**(1 if 'mse' in k else 2) for r in rows if r['method']==method]) for method in ('base','auto')]
        eff.append(dict(quantity=k,N=12,base_risk=a,auto_risk=b,eff=a/b))
    csvout('thermal_eff',eff)
    print('matched Gaussian',sum(r['decision'] for r in rows if r['method']=='auto'),'alerts',eff)
if __name__=='__main__':
    controls()
    if '--pilot' not in sys.argv:thermal()
