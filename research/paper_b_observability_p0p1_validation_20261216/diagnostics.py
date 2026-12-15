"""After unsealing only. No restart or choice of method from these data."""
from analysis_tables import *
from evaluate import locked
def extra():
    locked()
    t0=d.clock()
    P=np.load(WORK/'held/reference.npz')['projection']
    est=cb.csvread(DATA/'results.csv')
    z=cb.csvread(DATA/'all_estimates.csv')
    bypath={x['path']:x for x in z}
    checks={}
    for n in ('G3','R3'):
        for j in range(10):
            a=np.load(pred(n,0,j))
            checks[n,j]=a['raw']
    table=[]
    for n in ['G3','R3']:
        m=[model(n,f) for f in h.FS]
        c=[cfg(n,f) for f in h.FS]
        clean=[]
        for k,f in enumerate(h.FS):
            with np.load(WORK/'waves'/f'{seq(n,0)}_{round(f*1000)}.npz') as r:
                blank=h.block(r['blank'],c[k])[0]
                clean.append(np.stack([h.block(z,c[k])[0]-blank for z in r['z']]))
        y=np.stack(clean,axis=1)
        for j in range(10):
            A,r,*_=v.Raw(m,c,dict(y=y),j,'empty',n).evaluate(np.zeros(512))
            obs=(-r).reshape(2,4,200);dir=(A@P[j].ravel()).reshape(2,4,200)
            for level in ['single','prefix']:
                for k,f in enumerate(h.FS):
                    sl=slice(0 if level=='prefix' else k,k+1)
                    a,b=obs[:,sl].ravel(),dir[:,sl].ravel()
                    table.append(dict(layout=n,target=j+1,mode=level,GHz=f,cosine=a@b/(la.norm(a)*la.norm(b)),
                                   dot=a@b,wave_norm=la.norm(a),tangent_norm=la.norm(b)))
    record('frequency_directions.csv',table)
    s=cb.csvread(DATA/'metrics.csv')
    ir=np.random.default_rng(16121901).integers(0,10,(10000,10))
    cor=[];rep=[]
    for slots in (LAYOUTS,LAYOUTS[1:]):
        for feat in ('rank','odd','D','E27'):
            x=np.array([float(next(r for r in s if r['layout']==n and r['solver']=='RWG' and r['background']=='sphere' and r['assembly']=='known' and r['schedule']=='plan')[feat]) for n in slots])
            values={}
            for a in ('zero','sphere','continuation'):
                m=np.array([[float(r['rel']) for r in sorted(est,key=lambda r:int(r['target'])) if r['layout']==n and r['assembly']=='0' and r['strategy']==a] for n in slots]).T
                values[a]=(float(rho(x,np.median(m,axis=0))),rho(x,np.median(m[ir],axis=1)))
            for a,b in [('sphere','zero'),('continuation','zero'),('continuation','sphere')]:
                l,h0=ci(values[a][1]-values[b][1]);cor.append(dict(layouts=len(slots),feature=feat,A=a,B=b,delta=values[a][0]-values[b][0],lo=l,hi=h0))
    record('change_correlation.csv',cor)
    for n in ARMS:
        for how in ('zero','switched'):
            q=sorted([r for r in est if r['layout']==n and r['strategy']==how and int(r['assembly'])>0],key=lambda r:(int(r['target']),int(r['assembly'])))
            def central(t):return np.median(np.median(np.array(t).reshape(10,10),axis=1))
            old=np.array([float(a['rel']) for a in q])
            ext=[bypath[a['path'].replace('pred/','extended/')] if a['stop']=='limit' else a for a in q]
            new=np.array([float(a['rel']) for a in ext])
            rep.append(dict(layout=n,strategy=how,limits=sum(a['stop']=='limit' for a in q),old=central(old),new=central(new),max_change=np.max(abs(new-old)),
                    still_capped=sum(a['stop']=='limit' for a in ext),**win(new,old)))
    record('budget_sensitivity.csv',rep)
    # Directional near-zeros and outliers remain visible.
    stats=[]
    for n in ('G3','R3'):
        for how in ('zero','sphere','continuation','VPD','restart'):
            q=sorted([r for r in est if r['layout']==n and r['strategy']==how],key=lambda r:int(r['target']))
            for j,r in enumerate(q):
                p=np.load(WORK/r['path']);t=checks[n,j]
                stages=p['stage_stops'].tolist() if 'stage_stops' in p else [r['stop']]
                stats.append(dict(layout=n,strategy=how,target=j+1,relative=r['rel'],H=r['H'],O=r['O'],rms=r['rms'],
                             both=r['both'],calls=r['nfev'],stages=r['stages'],reason=' | '.join(stages),change_in_raw=la.norm(p['raw']-t)/40))
    record('initial_endpoints.csv',stats)
    d.dump(WORK/'logs/diagnostics.json',d.runtime(t0))
if __name__=='__main__':extra()
