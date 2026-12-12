"""Offline assessment of the revised discrepancy trigger, after both extra seals."""
from score_a import *
from physical_modes import port_modes,compare
from interval_a import chords,pr_bound
from fresh import circuits
def run():
    start,cpu=perf_counter(),process_time()
    challenge={r['id']:r for r in circuits()}
    assert list(challenge.values())==json.loads((HERE/'fresh.json').read_text())
    cohorts={'plus':read('a_observations.csv'),'fresh':read('a_fresh_ids.csv')}
    for panel,items in cohorts.items():
        seal=json.loads((RUN/panel/'sealed.json').read_text())
        assert set(seal['ids'])=={x['token'] for x in items} and seal['N']==len(items)
    rows=[];groups=[];replay=[];links=[];modes=[];scatter=[]
    for panel,items in cohorts.items():
        for name in sorted({x['object'] for x in items}):
            fresh=panel=='fresh'
            methods=('local','band','v1','minimal','robust','plus') if fresh else ('plus',)
            if fresh:q,bg=(net.circuit(challenge[name],t,frequency=F*1e9) for t in (True,False))
            else:q,bg=truth(name,F*1e9)
            with np.load((RUN/'fresh' if fresh else RUN)/'vault'/f'{name}.npz') as v:
                x=v['x']
                np.testing.assert_allclose(v['q'],q[YIDX],atol=2.e-12)
            ref=norm(q-bg)
            floor,d,_,_=chords(name,F,q,bg)
            actual=port_modes(name)
            modes+=actual if fresh else []
            pts=[]
            for ob in [r for r in items if r['object']==name]:
                file=RUN/panel/'predictions'/(ob['token']+'.npz')
                with np.load(file) as h:z=dict(h)
                n=int(z['n'])
                info=json.loads(file.with_suffix('.json').read_text())['plus']
                threshold=info['N']+5*np.sqrt(2*info['N'])
                trigger=info['original_sse']>threshold and info['local_sse']<.8*info['N']
                assert trigger==info['triggered']
                admitted=[c['bic'] for c in info['candidates'] if not c['failure'] and c['admitted']]
                np.testing.assert_allclose(min([info['original_bic']]+admitted),info['bic'],rtol=1e-12)
                if not trigger:np.testing.assert_array_equal(z['robust_q'],z['plus_q'])
                if not fresh:
                    with np.load(RUN/'predictions'/file.name) as raw:
                        for k in ('q','x','coeff','poles'):np.testing.assert_array_equal(z['robust_'+k],raw['robust_'+k])
                if ob['mode']=='clean' or ob['mode'].startswith('thermal'):pts.append(z['plus_q'])
                for m in methods:
                    rec=dict(panel=panel,object=name,mode=ob['mode'],token=ob['token'],method=m)
                    k=z[m+'_q']
                    if m in ('local','band'):
                        y=interp(k)
                    else:
                        c=z[m+'_coeff'];p=z[m+'_poles'];u=z[m+'_pre_coeff']
                        y=direct(c,p,n);Y=direct(u,p,n)
                        assert vf.audit(p,c,n)[0]['certified']
                        np.testing.assert_allclose(y[YIDX],k,rtol=1e-9,atol=1e-9)
                        delta=norm(y-q)
                        up=100*(np.maximum(delta[1:],delta[:-1])+d+pr_bound(p,c,n,F))/floor
                        predicted=[dict(center=a.imag,damping=-a.real,q=abs(a)/(-2*a.real)) for a in p]
                        tests,hit=compare(name,ob['mode'],m,predicted,actual)
                        links+=hit
                        rec.update(order=int(z[m+'_order']),upper=up.max(),pre_pct=(100*norm(Y-q)/ref).max(),
                                trigger=int(trigger),changed=int(info['changed']),old_sse_N=info['original_sse']/info['N'],
                                new_sse_N=info['sse']/info['N'],threshold_N=threshold/info['N'],**tests)
                    err=100*norm(y-q)/ref
                    rec.update(sample_pct=err[YIDX].max(),dense_pct=err.max(),worst_GHz=F[err.argmax()],
                               x_pct=(100*norm(z[m+'_x']-x)/norm(x)).max())
                    rows.append(rec)
            if not fresh:
                Q=np.stack(pts);assert len(Q)==4
                dev=100*norm(Q-Q.mean(0))/ref[YIDX]
                bias=100*norm(Q.mean(0)-q[YIDX])/ref[YIDX]
                scatter.append(dict(object=name,scatter=np.sqrt(np.mean(dev**2)),bias=np.sqrt(np.mean(bias**2))))
        for method in methods:
            for mode in (['clean'] if fresh else MODES+['all']):
                g=[r for r in rows if r['panel']==panel and r['method']==method and (mode=='all' or r['mode']==mode)]
                top=max(g,key=lambda t:t['dense_pct'])
                rec=dict(panel=panel,mode=mode,method=method,n=len(g),worst=top['object'],
                         pass5=sum(r['dense_pct']<=5 for r in g),pass2=sum(r['dense_pct']<2 for r in g),
                         pass15=sum(r['dense_pct']<1.5 for r in g))
                for field in ('sample_pct','dense_pct','x_pct','upper','pre_pct'):
                    if field in top:rec['max_'+field]=max(r[field] for r in g)
                for field in ('actual','estimated','hits_quarter','extra_quarter','missed_quarter'):
                    if field in top:rec[field]=sum(r[field] for r in g)
                groups.append(rec)
                print(panel,method,mode,top['object'],round(top['dense_pct'],4),rec['pass5'],flush=True)
    store('a_supplement.csv',rows);store('a_supplement_summary.csv',groups)
    store('a_supplement_matches.csv',links);store('a_fresh_modes.csv',modes);store('a_plus_scatter.csv',scatter)
    store('a_supplement_cost.csv',[dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-start)])
if __name__=='__main__':run()
