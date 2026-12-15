"""Score only after all 128 nominal and perturbed estimates have been persisted."""
from tangent import *
import csv
from collections import Counter
def guard():
    for arm in ARMS:
        for env in ENVS:
            for m in METHODS:
                for j in range(8):
                    assert fitpath(arm,env,m,j).exists()
def clean(arm,env):
    import acquire
    packet=read_y(arm,env)['y']
    target=[]
    for f in h.FS:
        a=np.load(acquire.file(arm,env,'new',f))
        cfg=ins.circuit(arm,f,env)
        target.append([ins.received(z,cfg)-ins.received(a['blank'],cfg) for z in a['z']])
    w=np.stack([np.sqrt(h.config(arm,f)[2]) for f in h.FS])[None,:,:,None]/h.SIG
    target=np.stack(target,1)
    def vector(v):
        z=(v*w).reshape(len(v),-1)
        return d.real(z.T).T
    return vector(target), vector(packet-target)
def evaluate(arm,env,m,j,xtrue,uid,nom,shift,noise,u0,s0,holds,long):
    import score
    path=fitpath(arm,env,m,j,long)
    sol=dict(np.load(path))
    x=sol['x']
    d0=0.
    if m=='E' and not long:
        parent=inv.fitpath(arm,env,'new','primary','empty',j)
        d0=d.rel(x,np.load(parent)['x'])
    if m=='A':
        sav=SCR/f'adapt_{arm}_{env}_{j+1:02d}.npz'
        u,s=split(np.load(sav)['matrix'])
    else:u,s=u0,s0
    np.testing.assert_allclose(s,sol['s'],rtol=1.e-8,atol=1.e-9)
    weight=lambda v:apply(u,s,m,v)
    raw=d.real(sol['raw'].ravel())
    resid=weight(raw)
    pen=inv.penalty(x,'primary')[0]
    np.testing.assert_allclose(.5*resid@resid+pen,sol['cost'],rtol=1.e-9)
    hist=sol['hist']
    effective=1600-np.sum(1-(1-factors(s,m))**2)
    t=[nom,shift,noise,raw]
    mp,gp,npow,rp=[np.linalg.norm(weight(v))**2 for v in t]
    me,ge,ne,re=[v@v for v in t]
    # Payload of small sufficient statistics for auditing all power ratios.
    powers=np.asarray([np.sum(v*v) for v in t])
    coordinates=np.stack([u.T@v for v in t])
    preds={}
    for f,k in ((3.,'H'),(3.6,'O')):
        a=holds[k]
        preds[k]=score.read(inv.wave(a,x)[0],f)-score.read(a[0],f)
    b=fitpath(arm,env,'E',j)
    extra=dict(np.load(b)) if m=='A' else {'wall_all':0.,'cpu_all':0.}
    row=dict(arm=arm,env=env,method=m,id=str(uid),limit=int(sol['limit']),
        **score.extent(x.reshape((8,8,8)),xtrue),training=np.sqrt(re/1600),adjusted=np.sqrt(rp/effective),
        signal_power=mp/me,shift_power=gp/ge,noise_power=npow/ne,shift_d=np.sqrt(ge),filtered_shift_d=np.sqrt(gp),
        signal_d=np.sqrt(me),effective=effective,nfev=len(hist),accepted=int(hist[:,4].sum()),stop=str(sol['stop']),
        cost=float(sol['cost']),kkt=float(sol['kkt']),residual=float(hist[:,6].max()),wall=float(sol['sec']),
        cpu=float(sol['cpu']),peakMiB=float(sol['MiB']),wall_fit_der=float(sol['wall_all']),
        cpu_fit_der=float(sol['cpu_all']),wall_with_E=float(sol['wall_all'])+float(extra['wall_all']),
        cpu_with_E=float(sol['cpu_all'])+float(extra['cpu_all']),parent_diff=d0)
    return row,preds,powers,coordinates
def report(rows):
    summary=[]
    for arm in ARMS:
        for e in ENVS:
            ref=[r for r in rows if (r['arm'],r['env'],r['method'])==(arm,e,'E')]
            for m in METHODS:
                group=[r for r in rows if (r['arm'],r['env'],r['method'])==(arm,e,m)]
                assert len(ref)==len(group)==8
                assert [r['id'] for r in ref]==[r['id'] for r in group]
                keys=['rel','inside','bg_rms','IoU','H','O','H_obs','O_obs','mass','volume',
                      'training','adjusted','signal_power','shift_power','noise_power','shift_d','filtered_shift_d',
                      'signal_d','effective','nfev','kkt']
                row=dict(arm=arm,env=e,method=m,n=8,**{k:np.median([r[k] for r in group]) for k in keys})
                for k in ('image','dual','dual_obs','all','all_obs','wall','cpu','wall_fit_der','cpu_fit_der','wall_with_E','cpu_with_E'):
                    row[k]=sum(r[k] for r in group)
                row['MiB']=max(r['peakMiB'] for r in group)
                row['max_resid']=max(r['residual'] for r in group)
                row['stops']=json.dumps(dict(Counter(r['stop'] for r in group)))
                keys=['rel','inside','bg_rms','IoU','H','O']
                wins=np.stack([np.array([(r[k]-b[k])*(-1 if k=='IoU' else 1)<0 for r,b in zip(group,ref)]) for k in keys])
                for k,v in zip(keys,wins):row[k+'_wins']=int(v.sum())
                row['four_wins']=int(np.sum(np.all(wins[[0,3,4,5]],axis=0)))
                row['delta_rel']=np.median([r['rel']-b['rel'] for r,b in zip(group,ref)])
                summary.append(row)
                print(arm,e,m,np.round([row[k] for k in keys],4),row['rel_wins'],row['dual'],row['all'],
                      np.round([row['signal_power'],row['shift_power']],4),flush=True)
    d.table(DATA/'summary.csv',summary)
def run():
    guard()
    import acquire,score
    t0=d.clock()
    X,ids=acquire.truth('new')
    ref=np.load(d.DATA/'offline/hold_S1_main_new.npz')
    holds={k:model.model('S1',f) for k,f in [('H',3.),('O',3.6)]}
    results=[];preds=[];powers=[];coords=[];additional=[]
    for arm in ARMS:
        nom,noise=clean(arm,'main')
        tol,noise2=clean(arm,'tol100')
        np.testing.assert_allclose(noise,noise2,rtol=1.e-9,atol=2.e-10)
        u,s=split(np.load(DATA/f'sphere_{arm}.npz')['matrix'])
        for env in ENVS:
            for m in METHODS:
                for j in range(8):
                    for long in (False,True):
                        if not fitpath(arm,env,m,j,long).exists():continue
                        row,pred,pwr,crd=evaluate(arm,env,m,j,X[j],ids[j],nom[j],tol[j]-nom[j],noise[j],u,s,holds,long)
                        for k in ('H','O'):
                            row[k]=d.rel(pred[k],ref[k][j])
                            row[k+'_obs']=d.rel(pred[k],ref[k+'_obs'][j])
                        row['dual']=int(row['H']<=.10 and row['O']<=.10)
                        row['dual_obs']=int(row['H_obs']<=.10 and row['O_obs']<=.10)
                        row['image']=int(row['rel']<=.45 and row['IoU']>=.65)
                        row['all']=row['image']*row['dual']
                        row['all_obs']=row['image']*row['dual_obs']
                        if long:
                            additional.append(row)
                            continue
                        results.append(row);preds.append(pred);powers.append(pwr);coords.append(crd)
    d.table(DATA/'samples.csv',results)
    if additional:d.table(DATA/'continuation.csv',additional)
    np.savez_compressed(DATA/'audit.npz',H=np.stack([p['H'] for p in preds]),O=np.stack([p['O'] for p in preds]),
        powers=np.stack(powers),coords=np.stack(coords))
    report(results)
    cost=[]
    for arm in ARMS:
        for f in h.FS:
            data=json.loads((prefix(arm,f)/'assembly_v2.json').read_text())
            for stage in ('build','mutual'):
                cost.append(dict(arm=arm,f=f,phase=stage,**data[stage]))
        for stage in ('fd','load','sphere'):
            data=json.loads((DATA/f'{stage}_{arm}.json').read_text())
            cost.append(dict(arm=arm,f='all' if stage!='fd' else '3.15',phase=stage,**{k:data[k] for k in ('sec','cpu','MiB')}))
        for e in ENVS:
            for m in METHODS:
                rows=[r for r in results if r['arm']==arm and r['env']==e and r['method']==m]
                cost.append(dict(arm=arm,f='all',phase=f'{e}_{m}',sec=sum(r['wall_fit_der'] for r in rows),
                                 cpu=sum(r['cpu_fit_der'] for r in rows),MiB=max(r['peakMiB'] for r in rows)))
    if additional:
        cost.append(dict(arm='all',f='all',phase='extended',sec=sum(r['wall_fit_der'] for r in additional),
                  cpu=sum(r['cpu_fit_der'] for r in additional),MiB=max(r['peakMiB'] for r in additional)))
    cost.append(dict(arm='all',f='all',phase='offline',**d.runtime(t0)))
    d.table(DATA/'cost.csv',cost)
    d.dump(DATA/'assembly.json',[json.loads((prefix(a,f)/'assembly_v2.json').read_text()) for a in ARMS for f in h.FS])
    print('worst baseline relative replay',max(r['parent_diff'] for r in results),'residual',max(r['residual'] for r in results),
          'extended',len(additional),'cost',sum(r['sec'] for r in cost),'cpu',sum(r['cpu'] for r in cost),'MiB',max(r['MiB'] for r in cost))
if __name__=='__main__':run()
