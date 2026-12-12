"""Summaries reducing all repeated conditions to six paired independent materials."""
from score import *
from boundary import take
ARMS=['baseline','mobile','original','combined']
MEAS=['rel','IoU','h3','out','hall','outH','inside','bg_rms','volume','train','train_sig','h3_err','out_err','h3_sig','out_sig','sec','cpu','MiB','nfev','tr']
def rows(p):return list(csv.DictReader(p.open()))
def results(band,arm,ref=6,tag='n5_r1_l150_main'):
    rr=rows(ident(band,arm,ref)/(tag+'_scores.csv'))
    assert [int(v['id']) for v in rr]==list(range(1,7))
    return np.array([[float(v[k]) for k in MEAS] for v in rr])
def summarize():
    r=[]
    for n,ref,k in [(5,6,.5),(5,6,1),(5,6,2),(6,8,1)]:
        tag=f'n{n}_r{k:g}_l150_main'
        table(DATA/f'summary_E_{ref}_{tag}.csv',one_group('E',ARMS,ref,tag))
    for i in range(1,4):
        band='P'+str(i);tag='n5_r1_l150_main'
        table(DATA/f'summary_{band}_6_{tag}.csv',one_group(band,['baseline','original','combined'],6,tag))
    cases={};det=[]
    for desc,n,ref,r in [('primary',5,6,1.),('half',5,6,.5),('double',5,6,2.),('fine',6,8,1.)]:
        cases[desc]={a:results('E',a,ref,f'n{n}_r{r:g}_l150_main') for a in ARMS}
    for desc,band,ref,tag in [('sharp','E',12,'n6_r1_l150_main'),('metal','G',6,'n5_r1_l150_fine')]:
        if (ident(band,'combined',ref)/(tag+'_scores.csv')).exists():
            cases[desc]={a:results(band,a,ref,tag) for a in ARMS}
    noise=[]
    for i in range(1,4):
        t={a:results(('N' if a in ARMS[:2] else 'P')+str(i),a) for a in ARMS}
        cases[f'seed{i}']=t;noise.append(t)
    for desc,items in [('unseen3',noise),('all4',[cases['primary']]+noise)]:
        cases[desc]={a:np.mean([item[a] for item in items],axis=0) for a in ARMS}
    full=[];audit=[]
    for label,vals in cases.items():
        for a,v in vals.items():
            for j,x in enumerate(v):det.append(dict(test=label,arm=a,id=j+1,**dict(zip(MEAS,x))))
            full.append(dict(test=label,arm=a,**dict(zip(MEAS,np.median(v,axis=0)))))
        for a,b in [('original','baseline'),('mobile','baseline'),('combined','baseline'),('mobile','original'),('combined','original'),('combined','mobile')]:
            diff=(vals[a][:,:8]-vals[b][:,:8])*np.r_[-1,1,-1,-1,-1,-1,-1,-1]
            wins=diff>0
            joint=wins[:,:4].all(1)
            log=dict(test=label,arm=a,ref=b,**dict(zip(MEAS[:8],wins.sum(0))),joint=sum(joint),also_all_H=sum(wins[:,:6].all(1)),
                     misses=' '.join(str(i+1) for i in np.flatnonzero(~joint)))
            for k,name in enumerate(MEAS[:6]):
                lo=np.median(np.stack([np.delete(diff[:,k],i) for i in range(6)]),axis=1)
                log[name+'_min']=diff[:,k].min();log[name+'_loo']=lo.min()
            audit.append(log)
    table(DATA/'paired.csv',audit);table(DATA/'primary.csv',full);table(DATA/'samples.csv',det)
def power(c,f,z):
    # Close a power-wave scattering matrix a second way. No use of the loaded inverse.
    l=loads(c,f);r=l.copy();r[:,hidden]=rest(f)
    y=np.linalg.inv(z[None]+I[None]*r[:,:,None])
    m=I[None]-100*y
    a=m[:,active,:][:,:,active];b=m[:,active,:][:,:,hidden]
    t=m[:,hidden,:][:,:,active];d=m[:,hidden,:][:,:,hidden]
    v=l[:,hidden]-1j*rest(f).imag;gamma=(v-50)/(v+50)
    first_term=(b*gamma[:,None])@t
    R=np.linalg.solve(np.eye(8)[None]-d*gamma[:,None,:],t)
    s=a+(b*gamma[:,None,:])@R
    zbc=drive(z,l)[0]
    mismatch=np.max(abs(zbc-s))
    smax=max(la.svdvals(x)[0] for x in s)
    return upper(s),first_term,mismatch,smax
def check_power(save=False):
    cfg=read('E');ans=[];targets=[];waves={}
    for a in ARMS:
        c=cfg[a];src=ident('E',a,6)
        acq=np.load(src/'offline.npz')
        for i,f in enumerate(c['fs']):
            z,d=take(view(c,f),f,'main',6)
            empty,ff,err,smax=power(c,f,z)
            ball_s,_,e2,s2=power(c,f,z+d[-1])
            x=loads(c,f)
            delta=np.array([db(rms(ff)),db(rms(ball_s-empty))])
            if a=='baseline':waves[f]=delta
            dev=delta-waves[f]
            assert max(abs(dev))<.001
            e3=rel(ff,first(z,x,f))
            # Isotropic centre sphere and empty network are invariant under the exact cube rotations.
            if not orientation(c,f):
                for j,t in enumerate(d[:6]):
                    target,_,e,s=power(c,f,z+t)
                    err=max(err,e,np.max(abs(target-acq['target'][j,i])))
                    smax=max(smax,s)
            assert max(err,e2,e3)<1e-9 and smax<1+1e-9
            ans.append(dict(arm=a,f=f,pose=view(c,f),rotation=orientation(c,f),first=delta[0],cal=delta[1],
                            dfirst=dev[0],dcal=dev[1],minX=x.imag.min(),maxX=x.imag.max(),max_error=max(err,e2,e3),
                            minR=x.real.min(),max_sv=max(smax,s2)))
            for j,t in enumerate(acq['target']):
                targets.append(dict(arm=a,f=f,id=j+1,active_dB=db(rms(t[i]-empty)),hidden_dB=db(rms(acq['h'][j,i]-acq['h0'][i]))))
    if save:
        table(DATA/'power.csv',ans);table(DATA/'object_power.csv',targets)
    return max(x['max_error'] for x in ans)
def inventory():
    groups=[]
    for p in sorted((DATA/'runs').glob('*/n*_l*_[mf]*.csv')):
        if p.stem.endswith('_scores'):continue
        rr=rows(p)
        def q(k):return np.array([float(v[k]) for v in rr])
        groups.append(dict(run=p.parent.name,tag=p.stem,count=len(rr),stopped=int((q('status')==0).sum()),
                           min_nfev=q('nfev').min(),max_nfev=q('nfev').max(),wall=q('sec').sum(),cpu=q('cpu').sum(),
                           peak=q('MiB').max(),reciprocity=q('zsym').max(),smax=q('peak').max()))
    table(DATA/'timings.csv',groups)
    print('Endpoint count',sum(x['count'] for x in groups),'reached limit',sum(x['stopped'] for x in groups))
    print('Wall / CPU / peak',sum(x['wall'] for x in groups),sum(x['cpu'] for x in groups),max(x['peak'] for x in groups))
    cache_stats()
if __name__=='__main__':
    summarize();print('Independent loaded circuit discrepancy',check_power(True));inventory()
