"""Offline verification of assembly transfer. The online selector has already run."""
from lots_fit import *
from csv import DictReader
from collections import Counter
def extract(path):
    with path.open() as f:return list(DictReader(f))
def seal():
    for a,e in CONDITIONS:
        for j in range(8):
            for m in ('E','S'):
                assert fitpath(a,e,m,j).exists()
    dec=extract(DATA/'lots/decisions.csv')
    assert len(dec)==16
    for r in dec:
        fit=np.load(fitpath(r['arm'],r['env'],'E',int(r['j'])-1))
        rms=np.linalg.norm(fit['raw'])/40
        assert abs(float(r['white_rms'])-rms)<1.e-9
        assert r['chosen']==('S' if rms>1.25 else 'E')
    return {(r['env'],int(r['j'])-1):r['chosen'] for r in dec}
def cohort(env):return 'confirm' if env in ('ref8','lot8') else 'new'
def wave_effect(arm,env,j,u,s):
    key=cohort(env)
    baseline=np.load(ins.runpath(arm,'main',key))['y'][j]
    measured=packet(arm,env)['y'][j]
    w=np.stack([np.sqrt(h.config(arm,f)[2]) for f in h.FS])/h.SIG
    v=d.real(((measured-baseline)*w[:,:,None]).ravel())
    energy=float(v@v)
    ratio=0. if energy==0 else float(np.sum(apply(u,s,'S',v)**2)/energy)
    return np.sqrt(energy),ratio
def check_new():
    """Recompose the measured packet from independently stored impedances and loads."""
    path=DATA/'lots'
    result=np.load(path/'legal.npz')['y']
    recon=np.empty_like(result)
    for j in range(8):
        for k,f in enumerate(h.FS):
            ref=np.load(path/f'lot{j+1:02d}_{round(f*1000)}.npz')
            ge=70620100+2*j
            assert int(ref['gs'])==ge and int(ref['es'])==ge+1
            l,ix,w,t,phase=ins.circuit('S2',f,'tol100',ge+1)
            for b in range(20):
                dz=[]
                for z in (ref['z'],ref['blank']):
                    k0=np.linalg.inv(z+np.diag(l[b]))
                    dz.append(-100*k0[np.ix_(ix[b],ix[b])])
                recon[j,k,b]=((dz[0]-dz[1])*phase[b,:,None]*phase[b,None,:])[h.U]
    rng=np.random.default_rng(13122029)
    w=np.stack([h.plan('S2',f)[2] for f in h.FS])
    recon+=h.SIG*(rng.standard_normal(result.shape)+1j*rng.standard_normal(result.shape))/np.sqrt(w[None,:,:,None])
    return d.rel(recon,result)
def endpoint(arm,env,m,j,ref,uid,common,models,u,s,ext=False):
    import score
    sol=dict(np.load(fitpath(arm,env,m,j,ext)))
    x=sol['x']
    row=dict(arm=arm,env=env,method=m,chosen=m,id=str(uid),limit=int(sol['limit']),
             **score.extent(x.reshape(8,8,8),ref),nfev=len(sol['hist']),
             training=np.linalg.norm(sol['raw'])/40,accepted=int(sol['hist'][:,4].sum()),
             residual=float(sol['hist'][:,6].max()),stop=str(sol['stop']),kkt=float(sol['kkt']),
             cost=float(sol['cost']),wall=float(sol['wall_all']),cpu=float(sol['cpu_all']),MiB=float(sol['MiB']))
    dz=0.
    if not ext and m=='E' and env!='lot8':
        prior='main' if env=='ref8' else env
        old=inv.fitpath(arm,prior,cohort(env),'primary','empty',j)
        dz=d.rel(x,np.load(old)['x'])
    row['parent_diff']=dz
    # Re-check the final objective without the iterative solver.
    raw=d.real(sol['raw'].ravel())
    energy=raw@raw
    if m=='S':
        energy-=np.sum((u.T@raw)**2*(s*s/(3+s*s)))
    obj=.5*energy+inv.penalty(x,'primary')[0]
    np.testing.assert_allclose(obj,row['cost'],rtol=1.e-8,atol=1.e-9)
    pred={}
    for f,k in ((3.,'H'),(3.6,'O')):
        a=models[k]
        pred[k]=score.read(inv.wave(a,x)[0],f)-score.read(a[0],f)
        for suffix in ('','_obs'):
            row[k+suffix]=d.rel(pred[k],common[k+suffix][j])
    row['dual']=int(row['H']<=.10 and row['O']<=.10)
    row['dual_obs']=int(row['H_obs']<=.10 and row['O_obs']<=.10)
    row['image']=int(row['rel']<=.45 and row['IoU']>=.65)
    row['all']=row['image']*row['dual']
    row['all_obs']=row['image']*row['dual_obs']
    row['shift_norm'],row['shift_retained_S']=wave_effect(arm,env,j,u,s)
    return row,pred
def aggregate(rows):
    out=[]
    for a,e in CONDITIONS:
        get=lambda m:[r for r in rows if (r['arm'],r['env'],r['method'])==(a,e,m)]
        base=get('E')
        for m in ('E','S','G'):
            sub=get(m)
            if not sub:continue
            assert len(sub)==8
            assert [x['id'] for x in sub]==[x['id'] for x in base]
            med=['rel','inside','bg_rms','IoU','H','O','H_obs','O_obs','mass','volume','training','shift_norm','shift_retained_S','kkt']
            s=dict(arm=a,env=e,method=m,n=8,selected_S=sum(r['chosen']=='S' for r in sub),
                   **{k:np.median([r[k] for r in sub]) for k in med})
            for k in ('dual','dual_obs','image','all','all_obs','wall','cpu','nfev'):
                s[k]=sum(r[k] for r in sub)
            s['MiB']=max(r['MiB'] for r in sub)
            s['max_residual']=max(r['residual'] for r in sub)
            s['stop']=json.dumps(dict(Counter(r['stop'] for r in sub)))
            keys=['rel','IoU','H','O','inside','bg_rms']
            wins=np.stack([np.array([(r[k]-b[k])*(-1 if k=='IoU' else 1)<0 for r,b in zip(sub,base)]) for k in keys])
            for k,w in zip(keys,wins):s[k+'_wins']=int(sum(w))
            s['four_wins']=int(sum(wins[:4].all(axis=0)))
            s['delta_rel']=np.median([r['rel']-b['rel'] for r,b in zip(sub,base)])
            out.append(s)
            print(a,e,m,np.round([s[k] for k in keys],5),s['selected_S'],s['rel_wins'],s['dual'],s['all'],s['stop'],flush=True)
    return out
def run():
    dec=seal()
    import acquire
    path=DATA/'lots';t0=d.clock()
    recon=check_new()
    assert recon<1.e-10
    models={'H':model.model('S1',3.),'O':model.model('S1',3.6)}
    rows=[];long=[];pred=[]
    for a,e in CONDITIONS:
        key=cohort(e)
        X,ids=acquire.truth(key)
        ref=np.load(d.DATA/f'offline/hold_S1_main_{key}.npz')
        u,s=split(np.load(DATA/f'sphere_{a}.npz')['matrix'])
        for j in range(8):
            pair={}
            for m in ('E','S'):
                arg=(a,e,m,j,X[j],ids[j],ref,models,u,s)
                result,wave=endpoint(*arg)
                rows.append(result);pred.append(wave)
                pair[m]=(result,wave)
                if result['stop']=='limit':
                    long.append(endpoint(*arg,ext=True)[0])
            if key=='confirm':
                sel=dec[e,j];q,wave=pair[sel];g=dict(q,method='G')
                if sel=='S':
                    for k in ['nfev','wall','cpu','accepted']:g[k]+=pair['E'][0][k]
                    g['stop']=pair['E'][0]['stop']+' then '+g['stop']
                rows.append(g);pred.append(wave)
    assert len(rows)==112
    d.table(path/'samples.csv',rows)
    if long:d.table(path/'extension.csv',long)
    d.table(path/'summary.csv',aggregate(rows))
    np.savez_compressed(path/'pred.npz',H=np.stack([r['H'] for r in pred]),O=np.stack([r['O'] for r in pred]))
    perf=d.runtime(t0)
    aq=extract(path/'acquisition.csv');setup=extract(path/'load.csv')
    q=json.loads((path/'pack.json').read_text())
    time=[dict(phase='acquisition',sec=sum(float(r['sec']) for r in aq),cpu=sum(float(r['cpu']) for r in aq),MiB=max(float(r['MiB']) for r in aq)),
          dict(phase='pack',**q),dict(phase='setup',sec=sum(float(r['sec']) for r in setup),cpu=sum(float(r['cpu']) for r in setup),MiB=max(float(r['MiB']) for r in setup))]
    for name,group in (('confirm',[r for r in rows if r['method']!='G' and r['env'] in ('ref8','lot8')]),
                        ('boundary',[r for r in rows if r['env'] in ('tol50','fine')]),('extended',long)):
        if group:
            time.append(dict(phase=name,sec=sum(r['wall'] for r in group),cpu=sum(r['cpu'] for r in group),MiB=max(r['MiB'] for r in group)))
    time.append(dict(phase='offline',**perf))
    d.table(path/'cost.csv',time)
    info=dict(packet_diff=recon,old_diff=max(r['parent_diff'] for r in rows),extended=len(long),
        total_seconds=sum(r['sec'] for r in time),cpu=sum(r['cpu'] for r in time),MiB=max(r['MiB'] for r in time),
        max_forward=max(float(r['err']) for r in aq),max_recip=max(float(r['recip']) for r in aq),
        max_inverse=max(r['residual'] for r in rows))
    print(info)
    d.dump(path/'audit.json',info)
if __name__=='__main__':run()
