"""Read-only E2 check against the original prospective wave packets and scores.

There is no Maxwell solve and no reconstruction here. Resolve all 12 by 12
networks again from the stored raw multiport responses and known noise draws.
"""
from ablation import *
from collections import defaultdict

RAW=Path(os.getenv('PB_IMAGING_DATA',REPO/'.artifacts'/P0.name))
ACTIVE=np.array([1,4,7,10])
AUX=np.setdiff1d(np.arange(12),ACTIVE)
M,N=np.triu_indices(4)
def rows(file):
    with (P0/'data'/file).open(newline='') as stream:return list(csv.DictReader(stream))

def packet(n,f,assembly,elec,noise,folder):
    # Read the exact nominal or displaced multiport solutions (geometry already applied).
    a=LOCK[n]['plan'][str(f/1000.)]
    c=np.asarray(a['codes']);w=np.asarray(a['weights'])
    assert not any(a['route'])
    bank=np.full((20,12),2 if f<=3010 else 1 if f<3400 else 0)
    bank[:,AUX]=c
    freq=f/1000.
    X=2*np.pi*freq*np.array([4.7,8.2,10.])/(1-(freq/np.array([12.7,8.3,7.4]))**2)
    nominal=(1.5+X/50+1j*X)[bank]
    load=nominal.copy()
    load[:,ACTIVE]+=50.
    ph=np.ones((20,4),complex)
    if assembly:
        tol=elec[np.arange(12)[None,:],bank,:]
        load+=.10*nominal.real*tol[:,:,0]
        delay=np.exp(1j*np.deg2rad(tol[:,:,1]))
        ph=delay[:,ACTIVE]
        gamma=(load[:,AUX]-50)/(load[:,AUX]+50)*delay[:,AUX]
        load[:,AUX]=50*(1+gamma)/(1-gamma)
    with np.load(RAW/'waves'/f'{folder}_{f}.npz') as t:
        Z=np.concatenate([t['blank'][None],t['z']])
        assert Z.shape==(11,12,12) and int(t['edges'])==1968
    I=np.eye(12)
    p=np.linalg.solve(Z[:,None]+I*load[None,:,:,None],I[:,ACTIVE])
    S=np.eye(4)-100*p[:,:,ACTIVE,:]
    upper=S[:,:,M,N]*ph[None,:,M]*ph[None,:,N]
    return upper[1:]-upper[0]+noise/np.sqrt(w)[None,:,None]

def verify_plan():
    ledger=defaultdict(list)
    for rec in rows('schedules.csv'):
        if rec['version']=='plan':
            ledger[rec['layout'],round(1000*float(rec['GHz']))].append(rec)
    records=[]
    for n in LOCK:
        for f in TONES:
            c=LOCK[n]['plan'][str(f/1000.)]
            v=ledger[n,f]
            assert [int(p['state']) for p in v]==list(range(1,21))
            assert c['codes']==[[int(p['L'+str(i)]) for i in range(1,9)] for p in v]
            assert c['route']==[int(p['route']) for p in v]==[0]*20
            assert c['weights']==[float(p['dwell']) for p in v]
            assert abs(sum(c['weights'])-20)<1.e-9 and min(c['weights'])>=.035
            assert len(set(map(tuple,c['codes'])))==20
            for j,r in enumerate(v):
                records.append(dict(schedule='locked_plan',layout=n,MHz=f,slot=j+1,
                    word=''.join(map(str,c['codes'][j])),route=0,dwell=c['weights'][j],
                    source=f'locked/designs.json#{n}/plan/{f/1000.}',ledger='data/schedules.csv'))
    write('E2_imaging_schedule.csv',records)

def replay():
    obs={r['observation_id']:r for r in rows('observations.csv')}
    with np.load(RAW/'truth/inputs.npz') as p:
        noise=p['noise'];elec=p['elec']
    evidence=[]
    for n in LOCK:
        lname=n.replace('*','star')
        for i in (range(1) if n in ('R3','G3') else range(11)):
            folder=f'{lname}_{i:02d}'
            with np.load(RAW/'legal'/f'{folder}.npz') as d:y=d['y']
            assert y.shape==(10,4,20,10)
            for j,f in enumerate(TONES):
                repeat=packet(n,f,i,elec[i],noise[i,:,j],folder)
                err=np.abs(y[:,j]-repeat)
                assert err.max()<1.e-12,(n,i,j,err.max())
                for idx in range(10):
                    oid=f'pb16_target_{idx+1:02d}/{lname}/assembly{i:02d}/16to8/2700-3000-3150-3500_K20/fit'
                    assert obs[oid]['path'].endswith(f'/legal/{folder}.npz')
                    evidence.append(dict(schedule='locked_plan',layout=n,assembly=i,target=idx+1,MHz=f,
                        observation_id=oid,source=obs[oid]['path'],wave=f'waves/{folder}_{f}.npz',
                        phasors=200,max_abs=err[idx].max(),RMS=np.sqrt(np.mean(err[idx]**2))))
    assert len(evidence)==2720
    write('E2_imaging_packets.csv',evidence)
    return evidence

def scores(evidence):
    # Rebuild all reported medians, preserving the target x assembly design.
    by_method=defaultdict(dict)
    errors=defaultdict(float)
    for r in evidence:
        key=(r['layout'],'nominal' if r['assembly']==0 else 'offset')
        errors[key]=max(errors[key],r['max_abs'])
    for v in rows('results.csv'):
        a,j=int(v['assembly']),int(v['target'])
        key=('nominal' if a==0 else 'offset',v['layout'],v['strategy'])
        assert (j,a) not in by_method[key] and int(v['budget'])==48
        by_method[key][j,a]=v
    out=[]
    for row in rows('summary.csv'):
        n,m,c=row['layout'],row['strategy'],row['condition']
        K=by_method[c,n,m]
        slot='S1' if n=='Virtual VNA' else n
        ids=[0] if c=='nominal' else list(range(1,11))
        assert len(K)==int(row['count'])==len(ids)*10
        kept=[K[j,a] for j in range(1,11) for a in ids]
        hits=sum(int(r['trigger']) for r in kept)
        passed=[float(r['H'])<=.10 and float(r['O'])<=.10 for r in kept]
        assert [int(r['both']) for r in kept]==passed
        dual=sum(passed)
        if m=='switched':
            direct=by_method[c,n,'zero']
            for key,v in K.items():
                use=float(direct[key]['rms'])>1.25
                assert bool(int(v['trigger']))==use and v['method']==('soft' if use else 'zero')
                assert use or v['path']==direct[key]['path']
        assert hits==int(row['triggered']) and dual==int(row['dual_wave'])
        assert (slot,c) in errors
        metrics={}
        for col in ('rel','IoU','inside','bg_rms','excess','H','O','rms','total_sec','total_calls'):
            x=np.asarray([float(q[col]) for q in kept]).reshape(10,len(ids))
            metrics[col]=np.median(np.median(x,axis=1))
            assert abs(metrics[col]-float(row[col]))<1.e-12
        out.append(dict(schedule='locked_plan',schedule_layout=slot,layout=n,condition=c,strategy=m,
              targets=10,assemblies=len(ids),pairs=len(K),triggered=hits,H_O_pass=dual,
              **metrics,archive_rel_CI_lower=row['rel_lo'],archive_rel_CI_upper=row['rel_hi'],
              active_wave_max_abs=errors[slot,c],metric_source='data/results.csv',
              interval_source='data/summary.csv',schedule_source='locked/designs.json'))
    assert len(out)==len(by_method)==50
    write('E2_imaging_replay.csv',out)
    return out

def audit():
    verify_plan()
    allobs=replay()
    result=scores(allobs)
    print('Paired imaging audit:',len(allobs),'tone packets,',len(result),'summary rows;',
          'largest absolute error',max(r['max_abs'] for r in allobs))
if __name__=='__main__':audit()
