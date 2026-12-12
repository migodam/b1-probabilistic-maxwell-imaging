"""Offline replay. --waves regenerates endpoint measurements from recovered arrays."""
from aggregate import *
def discrepancy(x,y):
    assert x.shape==y.shape
    return float(np.max(abs(x-y)))
def check_solutions(waves=False,strict=True):
    start=clock()
    xfine=np.load(ROOT/'kernel/data/parents.npz')['fine']
    files=sorted((DATA/'runs').glob('*/n*_main.csv'))+sorted((DATA/'runs').glob('*/n*_fine.csv'))
    high=0.;score=0.;nend=0;stops=[]
    report=[]
    for p in files:
        d=p.parent;tag=p.stem
        entry=json.loads((d/'acquire.json').read_text())
        cfg=entry['cfg'];nref=entry['n'];fs=cfg['fs'];ix=fs.index(3.)
        logs=rows(p);n=int(logs[0]['n']);metal=logs[0]['level']
        if not (d/(tag+'_scores.csv')).exists():
            if strict:raise ValueError(str(p))
            continue
        offline=rows(d/(tag+'_scores.csv'))
        truth,obs,fit,out,reader=[dict(np.load(d/(s+'.npz'))) for s in ['offline','legal',tag,'oob',tag+'_reads']]
        assert len(logs)==len(offline)==6 and np.all((fit['x']>=0)&(fit['x']<=4))
        seed=seed_noise(entry['noise']);sigma=SIG*np.sqrt(len(fs))
        np.testing.assert_allclose(obs['y'],truth['target']+np.stack([seed[f] for f in fs],axis=1)*np.sqrt(len(fs)),atol=1e-14,rtol=0)
        score0=0.;wave0=0.
        for j,(log,row) in enumerate(zip(logs,offline)):
            s=fit['s'][j];h=fit['h'][j];x=fit['x'][j];y=obs['y'][j]
            ck=geometry(x.reshape([n]*3),xfine[j])
            ck.update(metrics(h[ix],truth['h'][j,ix],truth['h0'][ix],'h3'))
            ck.update(metrics(h,truth['h'][j],truth['h0'],'hall'))
            ck.update(metrics(s,truth['target'][j],obs['blank'],'train'))
            ck.update(metrics(reader['out'][j],out['s'][j],out['s0'],'out'))
            ck.update(metrics(reader['outH'][j],out['h'][j],out['h0'],'outH'))
            ck['tr']=rms(s-y)/(np.sqrt(2)*sigma)
            ck['cost']=(la.norm(s-y)**2/sigma**2+la.norm(float(log['reg'])*(prior(n)@x))**2)/2
            assert int(log['id'])==j+1 and int(row['id'])==j+1
            if int(log['status'])==0:stops.append((d.name,p.name,j))
            for key,v in ck.items():score0=max(score0,abs(float(row[key])-v)/max(1,abs(v)))
        if waves:
            mats=load(cfg,n,fs,metal)
            s,h,q=exercise(cfg,fit['x'],mats)
            u,_,v,_=oob_waves(cfg,n,fit['x'],metal)
            wave0=max(discrepancy(a,b) for a,b in [(s,fit['s']),(h,fit['h']),(u,reader['out']),(v,reader['outH'])])
            del mats
        report.append(dict(arm=d.name,tag=tag,count=len(logs),max_score=score0,max_wave=wave0 if waves else None))
        nend+=6;score=max(score,score0);high=max(high,wave0)
    assert score<1e-9 and high<1e-9
    for name,tag,j in stops:
        if '_l60_' in tag:
            path=DATA/'runs'/name/tag.replace('_l60_','_l150_')
            assert path.exists() and int(rows(path)[j]['nfev'])>=60
    print('Reconstructed',nend,'endpoints,',len(stops),'at cap, max discrepancy',score,'wave replay',high if waves else 'disabled',flush=True)
    if waves:
        table(DATA/'replayed.csv',report)
        dump(DATA/'replayed.json',dict(n=nend,max_wave=high,max_score=score,**runtime(start)))
    return nend
def checks():
    print('Two ways of closing loads:',check_power())
    with np.load(DATA/'transfer.npz') as z:
        for row in rows(DATA/'transfer.csv'):
            wr=z[row['arm']+'_'+row['id']+'_'+('0' if row['observable']=='H3' else '1')]
            assert abs(la.norm(wr[0])-float(row['actual']))<1e-12
            assert rel(wr[1:4].sum(0),wr[0])<1.e-7 and rel(wr[4:6].sum(0),wr[2])<1.e-7
    for r in rows(DATA/'paired.csv'):
        pts=rows(DATA/'samples.csv')
        def select(k):
            return np.array([[float(y[v]) for v in MEAS[:6]] for y in pts if y['test']==r['test'] and y['arm']==k])
        delta=select(r['arm'])-select(r['ref'])
        assert delta.shape==(6,6)
        w=delta*np.array([-1,1,-1,-1,-1,-1])>0
        assert w[:,:4].all(axis=1).sum()==int(r['joint'])
        assert w.all(axis=1).sum()==int(r['also_all_H'])
    for r in rows(ROOT/'modal/data/audit_combined.csv'):
        with np.load(ROOT/'modal/data'/f"{r['arm']}_main_{r['state']}_combined.npz") as a:
            assert (a['active']>=1).sum()==int(r['active'])
            assert (a['hidden']>=1).sum()==int(r['hidden'])
    print('Six-object comparisons and complete modal spectra checked.')
if __name__=='__main__':
    check_solutions('--waves' in sys.argv,'--partial' not in sys.argv)
    checks()
