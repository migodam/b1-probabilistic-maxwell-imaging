"""Offline scorer. check_all() gates all access to the local-only held and nominal views."""
from pathlib import Path
import argparse,csv,json,sys,hashlib
import numpy as np
from packet import D,ROOT,CACHE,DATA,ORI,TARGETS,digest
sys.path.insert(0,str(ORI/'refine'))
from fresnel_dbim import Calibration,FIT_MHZ

OUT=CACHE/'official'
EVID=D/'evidence'
OLD=ROOT/'.artifacts/port_maxwell_gpu_fresnel_20261207'
ARCHIVE=OLD/'colab_t4/fresnel_verified_sealed/iop_processed'
PAPER=ROOT/'research/port_maxwell_full_audit_remediation_20261211/evidence/d_fresnel_summary.csv'
ARMS=('Native','LM','Cayley','Port-Cayley','Soft-CIE','Port-CIE','FFT-CIE-I','FFT-air')
H1=ARMS[1:6]
FINE=('LM','Port-CIE','Port-Cayley')
HIST=('dbim_continuation','dbim','cie')
GROUPS=('cross_only','in_pp','in_tp','out_pp','out_tp')
PHASES={'first':(OUT,ARMS),'h1':(OUT/'h1',H1)}
N=24
WIDTH=160.
def j(path):return json.loads(path.read_text())
def js(name,data):
    EVID.mkdir(exist_ok=True)
    (EVID/name).write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False))
def write(name,rows):
    EVID.mkdir(exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (EVID/(name+'.csv')).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=keys)
        out.writeheader();out.writerows(rows)
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def checkseal(p):
    for k,want in j(p).items():assert digest(p.parent/k)==want,(p,k)
def norm(z):return np.linalg.norm(z)
def flat(e):return {k:v for k,v in e.items() if isinstance(v,(float,int,str,bool))}
def time_points(rec):
    events=[e for e in rec['history'] if e['n']==24 and e.get('eligible')]
    accepted=[e for e in events if e['accepted']]
    a=rec['arm']
    if a in ('LM','Port-Cayley','Port-CIE'):
        for k in (0,3,6,12,20):
            if k<len(accepted):yield a+'@'+str(k),accepted[k]
    if a.startswith('FFT-'):
        trials=[e for e in events if e['event']=='trial']
        for e in trials[:2]+trials[-1:]:yield a+'@trial'+str(e['step']),e
def verify_fit(p):
    checkseal(p/'fit_seal.json')
    config=j(p/'manifest.json')
    for kind in ('inputs','code','addon'):
        if kind in config:
            assert j(CACHE/(kind+'.json'))==config[kind]
            for fn,want in config[kind].items():
                paths=(DATA/Path(fn).name,) if kind=='inputs' else (D/fn,ORI/'refine'/fn,ORI/fn)
                assert any(f.is_file() and digest(f)==want for f in paths),(p,fn)
    r=j(p/'receipt.json')
    t=r['target'];a=r['arm'];best=r['best']
    assert p.name==a and p.parent.name==t
    assert r['options']['budget']==210. and r['options']['dev_hold']==0
    assert 0<=best['wall']<210
    objective=.5
    residuals={(e['n'],e['id']):np.asarray(e['original']) for e in j(p/'residuals.json')}
    with np.load(p/'sealed.npz') as z:
        chi=z['chi'].astype(float)
        for group in ('proposals','coarse'):
            assert np.isfinite(z[group]).all() and np.all((z[group]>=0)&(z[group]<=7))
        if best['id']>=0:assert np.array_equal(z['proposals'][best['id']],chi)
        else:assert not chi.any()
        pred=z['fit_wave']
    for e in r['history']:
        if 'fit' not in e:continue
        res=residuals[(e['n'],e['id'])]
        assert res.shape[0]==(5 if e['n']==12 else 13)
        assert res.shape[1] in (36,117) and np.isfinite(res).all() and res.min()>=0
        assert res.max()==e['resmax'] and res.max()<=1e-5
        if e['accepted']:assert e['eligible'] and e['wall']<210
        if e['n']==24 and e['eligible']:objective=min(e['objective'],objective)
    assert abs(objective-best['objective'])<1e-12,(p,best,objective)
    with np.load(DATA/f'{t}_fit.npz') as z:k,y=z['keys'],z['waveform']
    cal=Calibration.load(DATA/'calibration.json')
    fit=np.empty_like(pred)
    offset=0
    for f in FIT_MHZ:
        ok=k[:,0]==f
        rows=ok.sum()
        fit[ok]=cal.by_frequency[f].map_wave(pred[offset:offset+rows],k[ok,4])
        offset+=rows
    assert offset==len(pred)
    pooled=float(norm(fit-y)/norm(y))
    assert abs(pooled-best['fit'])<1e-10,(p,pooled,best['fit'])
    return r
def checkread(p,myid):
    checkseal(p/'readout_seal.json')
    raw=j(p/'readout.json')
    assert raw['id']==myid
    assert len(raw['frequencies'])==17
    for f in raw['frequencies']:
        assert len(f['res'])==36 and max(f['res'])<=1e-5 and min(f['res'])>=0
def verify_h1():
    choice=j(OUT/'h1'/'chosen.json')
    scales=np.asarray(choice['grid'],float)
    assert np.array_equal(scales,[.015,.05,.15])
    values=[]
    for s in scales:
        one=[]
        for t in TARGETS:
            p=OUT/'pilotF'/t/str(float(s))
            checkseal(p/'fit_seal.json');receipt=j(p/'receipt.json')
            assert receipt['options']['dev_hold']==3
            assert receipt['best']['wall']<100
            chosen=next(e for e in receipt['dev'] if e['id']==receipt['best']['id'])
            one.append(chosen['validation'])
        values.append(one)
    raw=np.array(values)
    assert np.array_equal(raw,choice['errors'])
    regret=(raw/raw.min(axis=0)).max(axis=1)
    good=np.flatnonzero(regret<=1.03)
    winner=good[-1] if len(good) else np.flatnonzero(regret==regret.min())[-1]
    assert scales[winner]==choice['coefficient']
    for t in TARGETS:
        for a in H1:
            p=OUT/'h1'/t/a
            receipt=j(p/'receipt.json')
            coarse=[e for e in receipt['history'] if e['n']==12 and e.get('accepted')][-1]['fit']
            with np.load(p/'sealed.npz') as z:x=z['proposals'][0].astype(float)
            roughness=sum((np.diff(x,axis=k)**2).sum() for k in range(3))
            want=.001+scales[winner]*x.size*coarse**2/max(roughness,1e-12)
            assert abs(receipt['options']['smooth']/want-1)<1e-5

def independent_readout(p,t):
    """Check the calibration and PP-to-TP mapping using predicted PP only.

    Fit-frequency PP rows of this material were saved by the optimizer.
    The four other tones include both predicted PP and TP in the readout.
    """
    cal=Calibration.load(DATA/'calibration.json')
    with np.load(DATA/f'{t}_fit.npz') as z:k=z['keys']
    k=k[np.argsort(k[:,0],kind='stable')]
    with np.load(p/'sealed.npz') as z:pp=z['fit_wave']
    with np.load(p/'prediction.npz') as z:
        keys=z['keys'];field=z['physical'];raw=z['noleak'];pred=z['waveform']
    only=keys[:,4]==0
    anchors=np.r_[k,keys[only]]
    pure=np.r_[pp,field[only]]
    ids=encode(anchors)
    assert len(ids)==len(set(ids))
    lookup=encode(keys)
    order=lookup.argsort()
    idx=order[np.searchsorted(lookup[order],ids+1)]
    assert np.array_equal(lookup[idx],ids+1)
    assert np.max(np.abs(pred[only]-raw[only]))==0
    rows=[]
    for f in np.unique(keys[:,0]):
        h=cal.by_frequency[int(f)]
        matched=anchors[:,0]==f
        readout=idx[matched]
        pair=field[readout].conj()*h.gain_tp + pure[matched].conj()*h.leak_tp_from_pp
        peak=np.max(abs(pred[readout]-pair))
        rel=norm(pred[readout]-pair)/max(norm(pair),1e-25)
        assert rel<1e-5,(p,f,rel)
        rows.append(dict(MHz=f,paired=int(matched.sum()),relative=rel,absolute_max=peak))
    return rows

def traces(t):
    from trajectory import points
    dest=OUT/'checkpoints'/t
    checkseal(dest/'trace_seal.json')
    log=j(dest/'trace.json')
    assert log['code']==digest(D/'trajectory.py')
    prior=list(points(OUT,t))
    assert len(prior)==len(log['checkpoints'])
    with np.load(dest/'trace.npz') as z:
        keys=z['keys'];wave=z['wave'];res=z['residuals']
    assert wave.shape==(len(prior),6561) and np.isfinite(wave).all()
    assert res.shape==(len(prior),3,36) and np.isfinite(res).all() and res.min()>=0 and res.max()<=1e-5
    with np.load(DATA/f'{t}_predict_keys.npz') as z:request=z['keys']
    assert np.array_equal(keys,request[(request[:,0]>=7500)&(request[:,4]==1)])
    info=[]
    for i,(r,r0) in enumerate(zip(log['checkpoints'],prior)):
        assert all(r[k]==v for k,v in r0.items())
        phase=r['phase'];arm=r['arm']
        p=PHASES[phase][0]/t/arm
        assert r['material_hash']==digest(p/'sealed.npz')
        e=dict(**r,target=t,resmax=float(res[i].max()),shared_setup_s=sum(log['setup']),shared_n=len(prior))
        if r['final'] or (phase=='first' and arm in FINE):
            if not r['final']:p=p.parent/(arm+'@'+str(r['index']))
            checkseal(p/'readout_seal.json')
            with np.load(p/'prediction.npz') as z:
                k=z['keys'];idx=(k[:,0]>=7500)&(k[:,4]==1)
                assert np.array_equal(keys,k[idx])
                w=z['waveform'][idx]
            e['paired_rel']=float(norm(w-wave[i])/max(norm(w),1e-30))
            assert e['paired_rel']<1e-5
        info.append(e)
    return info,keys,wave

def check_all():
    verify_h1()
    seals={};instruments=[];starts=[]
    for phase,(base,arms) in PHASES.items():
        for t in TARGETS:
            for a in arms:
                p=base/t/a;r=verify_fit(p)
                checkread(p,r['best']['id'])
                who=dict(target=t,phase=phase,arm=a)
                instruments.extend([dict(**who,**row) for row in independent_readout(p,t)])
                start=j(p/'manifest.json')
                assert 'T4' in start['device']['gpu']
                starts.append(dict(**who,start=start['start_unix'],end=start['write_finished_unix'],
                              online_s=r['wall'],device=start['device']['gpu'].splitlines()[-1]))
                if phase=='first':
                    for sub,e in time_points(r):
                        if e['id']!=r['best']['id']:checkread(base/t/sub,e['id'])
                if a in FINE:
                    fine=OUT/'48'/phase/t/a
                    checkseal(fine/'fine_seal.json')
                    v=j(fine/'receipt.json')
                    assert v['original']==digest(p/'sealed.npz')
                    assert [s['frequency_MHz'] for s in v['metadata']]==[7500,7750,8000]
                    assert max(s['original_vie_residual_max'] for s in v['metadata'])<=1e-5
    for s in OUT.rglob('*_seal.json'):
        checkseal(s)
        seals[str(s.relative_to(OUT))]=dict(seal=digest(s),files=j(s))
    for t in TARGETS:traces(t)
    starts.sort(key=lambda r:r['start'])
    assert all(x['end']<=y['start'] for x,y in zip(starts,starts[1:]))
    write('clock',starts)
    write('calibration_check',instruments)
    js('hashes.json',seals)
    provenance={k:j(CACHE/(k+'.json')) for k in ('inputs','code','addon')}
    provenance['diagnostic']={k:digest(D/k) for k in ('endpoints.py','raw_control.py','recycle_control.py','trajectory.py')}
    js('provenance.json',provenance)
    js('h1_choice.json',j(OUT/'h1'/'chosen.json'))

def development():
    rows=[];cv=[];sweep=[]
    for name in ('pilotB','pilotC','pilotD','pilotE','pilotF'):
        path=(OUT if name=='pilotF' else CACHE)/name
        for rfile in sorted(path.glob('**/receipt.json')):
            d=j(rfile)
            common=dict(pilot=name,target=d['target'],arm=d['arm'],path=str(rfile.parent.relative_to(path)))
            best=d['best']
            dev=d.get('dev',[])
            with np.load(rfile.parent/'sealed.npz') as z:
                x=z['chi'];vals=z['proposals']
            rows.append(dict(**common,status=d['stop'],fit=best['fit'],best=best['id'],
                          best_wall=best['wall'],wall_incl_diagnostics=d['wall'],
                          CPU=d['cpu'],nonzero=int(np.count_nonzero(x)),peak=float(x.max()),
                          valid=next((e['validation'] for e in dev if e['id']==best['id']),None)))
            for e in dev:cv.append(dict(**common,**e))
            if name=='pilotD' and dev:
                all_x=vals[[e['id'] for e in dev]]
                energies=sum((np.diff(all_x,axis=k)**2).sum((1,2,3)) for k in (1,2,3))
                coarse=[e['fit'] for e in d['history'] if e['n']==12 and e.get('accepted')][-1]
                for scale in (0,.003,.005,.01,.015,.02,.025,.03,.04,.05,.08,.1,.2):
                    i=int(np.argmin(np.asarray([e['fit']**2 for e in dev])+scale*coarse**2*energies/energies[0]))
                    sweep.append(dict(**common,scale=scale,id=dev[i]['id'],ratio=energies[i]/energies[0],
                               val=dev[i]['validation'],regret=dev[i]['validation']/min(e['validation'] for e in dev)-1))
    write('development',rows);write('development_pp',cv);write('profile',sweep)
def metrics(a,y):
    d=a-y
    return dict(n=len(a),rel=float(norm(d)/norm(y)),rms=float(norm(d)/np.sqrt(len(a))))
def encode(k):
    k=k.astype(np.int64)
    return ((((k[:,0]*361+k[:,1])*181+k[:,2])*361+k[:,3])*2+k[:,4])
class Measured:
    def __init__(self,t):
        self.t=t
        with np.load(OLD/'scorer_raw'/f'{t}_held.npz') as z:
            self.keys=z['keys']
            self.raw=z['iop_scatter']
            self.group=z['group'].astype(str)
        with np.load(DATA/f'{t}_predict_keys.npz') as z:self.request=z['keys']
        assert set(self.group)==set(GROUPS)
        self.cal=Calibration.load(DATA/'calibration.json')
        assert self.cal.observation=='iop_processed'
    def score(self,p,fine=False):
        with np.load(p/'prediction.npz') as z:
            keys=z['keys']
            fields={'full':z['waveform']}
            if 'physical' in z.files:
                physical=z['physical']
                fields['phasor_only']=physical.conj()
                fields['gain_only']=z['noleak']
                for f in np.unique(keys[:,0]):
                    choose=keys[:,0]==f
                    instrument=self.cal.by_frequency[int(f)]
                    assert instrument.conjugate_model
                    chk=instrument.map_wave(physical[choose],keys[choose,4])
                    assert np.max(abs(chk-fields['gain_only'][choose]))<1e-12
        ids=encode(keys);order=ids.argsort()
        assert len(np.unique(ids))==len(keys)==(6561 if fine else 45927)
        request=self.request
        if fine:request=request[(request[:,0]>=7500)&(request[:,4]==1)]
        assert np.array_equal(ids[order],np.sort(encode(request)))
        sel=self.group=='out_tp' if fine else np.ones(len(self.group),bool)
        k=self.keys[sel];g=self.group[sel];y=self.raw[sel]
        index=order[np.searchsorted(ids[order],encode(k))]
        assert np.array_equal(k,keys[index])
        summary={};tones=[]
        for tag,wave in fields.items():
            wave=wave[index]
            for group in np.unique(g):
                use=g==group
                rec=metrics(wave[use],y[use])
                prefix='' if tag=='full' else tag+'_'
                summary.update({prefix+group+'_'+key:v for key,v in rec.items()})
                if tag=='full':
                    for f in np.unique(k[use,0]):
                        mask=use & (k[:,0]==f)
                        tones.append(dict(group=group,f_MHz=f,**metrics(wave[mask],y[mask])))
        return summary,tones
    def directions(self,p,who):
        # Descriptive partitions of the same blind rows, no extra independent targets.
        with np.load(p/'prediction.npz') as z:
            ids=encode(z['keys']);wave=z['waveform']
        use=self.group=='out_tp'
        key=self.keys[use];y=self.raw[use]
        order=ids.argsort()
        idx=order[np.searchsorted(ids[order],encode(key))]
        assert np.array_equal(ids[idx],encode(key))
        err=abs(wave[idx]-y)**2
        energy=abs(y)**2
        result=[]
        for kind,columns in [('TP-Tx',(1,2)),('Rx',(3,))]:
            values,labels=np.unique(key[:,columns],axis=0,return_inverse=True)
            counts=np.bincount(labels.ravel())
            d=np.bincount(labels.ravel(),weights=err)
            ref=np.bincount(labels.ravel(),weights=energy)
            assert len(values)==(81 if kind=='TP-Tx' else 36) and np.all(ref>0)
            for n,risk,power,count in zip(values,d,ref,counts):
                result.append(dict(**who,kind=kind,az=int(n[0]),polar=int(n[1]) if len(n)>1 else 90,
                              n=int(count),relative=np.sqrt(risk/power),fraction_of_total_error=risk/d.sum()))
        return result

def readout_info(p):
    raw=j(p/'readout.json')
    rows=raw['frequencies']
    return dict(readout_max=max(max(l['res']) for l in rows),readout_s=sum(l['seconds'] for l in rows),
                setup_shared_s=sum(l['shared_setup'] for l in rows),shared_n=len(raw['names']))
def training(r,chi,p):
    h=r['history']
    best=r['best']
    all_audits=[e for e in h if 'fit' in e]
    audits=[e for e in all_audits if e['n']==24 and e['eligible']]
    accepted=[e for e in audits if e['event']=='trial' and e['accepted']]
    mid=[e for e in h if e['n']==12 and e['event']=='stop']
    aux=[e for e in h if e['event']=='auxiliary']
    pk=j(p/'manifest.json')
    directions=[e for e in h if e['n']==24 and 'angle_open' in e]
    return dict(fit=best['fit'],selected=best['id'],best_s=best['wall'],stop=r['stop'],wall=r['wall'],
                overrun=max(0.,r['wall']-210),cpu=r['cpu'],wall_incl_write=pk['write_finished_unix']-pk['start_unix'],
                coarse_s=mid[-1]['wall'] if mid else None,coarse_stop=mid[-1]['reason'] if mid else None,
                setup_s=sum(e['seconds'] for e in h if e['event']=='prepare'),
                completed_audits=len(audits),accepted=len(accepted),auxiliary_steps=len(aux),
                aux_stage=aux[-1]['stage']+1 if aux else None,
                last_coefficient_RMS=aux[-1]['coefficient_rms'] if aux else None,
                completed_audit_s=sum(e['audit_seconds'] for e in audits),
                all_complete_checks_s=sum(e['audit_seconds'] for e in all_audits),
                train_max=max(e['resmax'] for e in all_audits),
                reciprocity=max((e.get('reciprocal_max') or 0 for e in all_audits),default=0),
                smooth=r['options']['smooth'],peak=float(chi.max()),nonzero=int(np.count_nonzero(chi)),
                roughness=sum(float(np.sum(np.diff(chi,axis=k)**2)) for k in range(3)),
                median_deg_open=float(np.median([e['angle_open'] for e in directions])) if directions else None,
                n_lu=sum(e['kind']=='LU' for e in audits),n_fft=sum(e['kind']=='FFT' for e in audits),
                **readout_info(p))
def classic_replay():
    rows=[];rates=[]
    for t in TARGETS:
        p=OUT/t/'FFT-air'
        if not (p/'fit_seal.json').exists():continue
        old=ARCHIVE/t/'cie'
        checkseal(p/'fit_seal.json')
        native=j(p/'receipt.json')
        oldrec=j(old/'sealed_receipt.json')
        archived=oldrec['fit_receipt']
        ledger=oldrec['fit_mvp_ledger']
        parts={k:sum(v.get(k,0) for v in ledger.values()) for k in
               ('fallback_rhs','fp64_audit_rhs','gpu_state_seconds','fp64_audit_seconds','block_arnoldi_rhs')}
        original=parts['fp64_audit_rhs']-parts['fallback_rhs']
        assert original==len(archived['audit'])*len(ledger)*36
        rates.append(dict(target=t,backend=oldrec['state_solver'],original_rhs=original,
                       fallback_fraction=parts['fallback_rhs']/original,**parts))
        steps={ev['step']:ev for ev in native['history'] if ev['event']=='trial' and ev.get('eligible')}
        oldindex=max(e['step'] for e in archived['audit'] if e['status']=='accepted')
        for z in archived['audit']:
            k=z['step']
            if k not in steps:continue
            event=steps[k]
            matdiff=None
            if k==oldindex:
                with np.load(p/'sealed.npz') as f:x=f['proposals'][event['id']].astype(float)
                with np.load(old/'material.npz') as f:orig=f['material'][0].astype(float)
                matdiff=float(norm(x-orig)/norm(orig))
            rows.append(dict(target=t,step=k,old_in_budget=z['completed_in_budget'],old_fit=z['fit_relative_l2'],
                             fit=event['fit'],absolute_difference=abs(event['fit']-z['fit_relative_l2']),
                             old_audit_s=z['audit_seconds'],audit_s=event['audit_seconds'],
                             ratio=z['audit_seconds']/event['audit_seconds'],material_rel=matdiff))
    write('classic_replay',rows);write('classic_old_ledger',rates)
def native_replay():
    rows=[]
    for t in TARGETS:
        p=OUT/t/'Native'
        old=ARCHIVE/t/'dbim_continuation'
        checkseal(p/'fit_seal.json')
        native=j(p/'receipt.json')
        archived=j(old/'sealed_receipt.json')['fit_receipt']
        n_coarse=sum(ev['event']=='accepted' for ev in archived['coarse_frequency_prefix']['history'])
        n_fine=sum(ev['event']=='accepted' for ev in archived['history'])
        steps=[ev for ev in native['history'] if ev['event']=='trial' and ev['n']==24 and ev['accepted']]
        if len(steps)<n_fine:continue
        ev=steps[n_fine-1]
        with np.load(p/'sealed.npz') as z:x=z['proposals'][ev['id']].astype(float)
        with np.load(old/'material.npz') as z:orig=z['material'][0].astype(float)
        rows.append(dict(target=t,arch_coarse=n_coarse,same_coarse=native['options']['coarse'],
                         paired_fine=n_fine,total_accepted=len(steps),fit_old=archived['final_training_rel_l2'],
                         fit_same_step=ev['fit'],fit_final=native['best']['fit'],
                         rel_same_step=float(norm(x-orig)/norm(orig)),wall_same_step=ev['wall']))
    write('native_replay',rows)

def timing_only():
    for phase,(base,arms) in PHASES.items():
        for t in TARGETS:
            for a in arms:
                p=base/t/a
                if (p/'fit_seal.json').is_file():
                    r=verify_fit(p);b=r['best']
                    print(t,phase,a,round(r['wall'],3),r['stop'],b['id'],round(b['fit'],6))


def paired_proposals():
    rows=[]
    for phase,(base,arms) in PHASES.items():
        for t in TARGETS:
            for arm,reference in [('Port-Cayley','Cayley'),('Port-CIE','Soft-CIE')]:
                p=base/t/arm;q=base/t/reference
                r=j(p/'receipt.json')
                directions=[e for e in r['history'] if e['n']==24 and e['event']=='direction']
                row=dict(target=t,phase=phase,arm=arm,reference=reference,
                         first_angle=directions[0]['angle_open'],
                         first_gradient_relative_change=directions[0]['relative_change_open'],
                         median_angle=float(np.median([d['angle_open'] for d in directions])))
                with np.load(p/'sealed.npz') as f,np.load(q/'sealed.npz') as g:
                    for key,a,b in [('start',f['proposals'][0],g['proposals'][0]),
                                    ('first_proposal',f['proposals'][1],g['proposals'][1]),
                                    ('selected',f['chi'],g['chi'])]:
                        row[key+'_distance']=float(norm(a.astype(float)-b)/max(norm(b.astype(float)),1e-20))
                rows.append(row)
    write('proposal_effects',rows)
def auxiliary_ledger():
    rows=[];terms=[]
    for target in TARGETS:
        with np.load(DATA/f'{target}_fit.npz') as z:keys=z['keys']
        for arm in ('FFT-air','FFT-CIE-I'):
            path=OUT/target/arm
            r=j(path/'receipt.json');s=r['stats']['classic']
            own={'target':target,'arm':arm}
            for f in s['frequencies']:
                k=keys[keys[:,0]==f['label']]
                _,counts=np.unique(k[:,1:3],axis=0,return_counts=True)
                rank=np.asarray(f['dominant_rank'])
                assert len(rank)==len(counts)==81 and (rank<=counts).all()
                rows.append(dict(**own,MHz=f['label'],n_source=len(rank),effective=int(rank.sum()),
                              available=int(counts.sum()),minimum=int(rank.min()),maximum=int(rank.max()),
                              full_count=int(np.sum(rank==counts)),frequency_mvp=f.get('green_rhs',None)))
            for row in s['history']:terms.append(dict(**own,**row))
    write('DPCS',rows)
    write('classic_iterations',terms)

def cost_ledger():
    ops=[];dur=[]
    for phase,(base,arms) in PHASES.items():
        for t in TARGETS:
            for a in arms:
                p=base/t/a
                info=j(p/'receipt.json')
                history=info['history']
                who=dict(phase=phase,target=t,arm=a)
                for k,table in info['stats'].items():
                    if k=='classic':continue
                    for f,panel in table.items():ops.append(dict(**who,n=int(k),MHz=int(f),**panel))
                part={}
                prev=0.
                for e in history:
                    assert prev<=e['wall']
                    cat=str(e['n'])+'_'+e['event']
                    part[cat]=part.get(cat,0.)+e['wall']-prev
                    prev=e['wall']
                part['finalize']=info['wall']-prev
                assert abs(sum(part.values())-info['wall'])<1e-7
                dur.append(dict(**who,wall=info['wall'],**part,
                                paid=sum(e['audit_seconds'] for e in history if 'fit' in e and e['eligible']),
                                late=sum(e['audit_seconds'] for e in history if 'fit' in e and not e['eligible']),
                                interrupted=sum(e.get('reason')=='audit_limit' for e in history),
                                tape_s=sum(e.get('lin_seconds',0.) for e in history),
                                cg_s=sum(e.get('cg_seconds',0.) for e in history)))
    write('calls',ops)
    write('costs',dur)

def process_times():
    rows=[]
    for phase,names in [('first',('officialRun','campaign')),('h1',('extraRun','second'))]:
        p=next((CACHE/(n+'.log') for n in names if (CACHE/(n+'.log')).exists()),None)
        if p is None:continue
        starts={}
        for line in p.read_text().splitlines():
            f=line.split()
            if len(f)==3 and f[0]=='enter':starts[f[1]]=float(f[2])
            if len(f)==4 and f[0]=='exit' and f[1] in starts:
                rows.append(dict(phase=phase,job=f[1],started=starts[f[1]],status=int(f[2]),elapsed_s=float(f[3])))
    if rows:write('process_times',rows)
def endpoint_table():
    records=[];spectra={}
    for t in TARGETS:
        for a in ('Port-Cayley','Port-CIE'):
            root=OUT/'verification'/t/a
            checkseal(root/'diagnostic_seal.json')
            row=j(root/'diagnostic.json')
            assert row['source_arm_hash']==digest(OUT/t/a/'sealed.npz')
            assert row['dimension']==3*row['nonzero'] and row['f_MHz']==7250
            for label in ('loaded','open'):
                assert row[label+'_leakage']==row[label+'_masked_jv']==0
                for key in ('M_rel','jv_rel','jh_rel','adj_rel','directional_rel'):
                    assert row[label+'_'+key]<1e-4
            with np.load(root/'spectrum.npz') as z:
                for key in z.files:
                    assert len(z[key])==row['dimension']
                    what=key.replace('_','_rho_',1)
                    assert abs(float(np.max(abs(z[key])))-row[what])<1e-10
                    spectra[f'{t}_{a}_{key}']=z[key]
            records.append(row)
    write('spectrum',records)
    np.savez_compressed(EVID/'eigenvalues.npz',**spectra)

def scores():
    # This must precede loading nominal geometry, held measurements or historical scores.
    check_all()
    endpoint_table()
    process_times()
    cost_ledger()
    auxiliary_ledger()
    paired_proposals()
    replay=[]
    for target in TARGETS:
        root=OUT/'recycle'/target
        checkseal(root/'control_seal.json')
        rows=j(root/'comparison.json')
        assert len(rows)==15
        replay.extend(rows)
    write('recycle',replay)
    checks=[]
    for target in TARGETS:
        path=OUT/'raw_check'/target
        checkseal(path/'control_seal.json')
        checks.extend(j(path/'control.json'))
    write('unprocessed_warm',checks)
    native_replay()
    classic_replay()
    from fresnel_geometry_score import TARGETS as NAMES,FRAMES,nominal_fraction,_voxel_metrics,_section
    development()
    paired_trace=[];directions=[]
    albums={};table=[];history=[];curves=[];trajectory=[];slices=[];byfreq=[];fine=[];controls=[]
    old=read(PAPER)
    for t in TARGETS:
        name=NAMES[t]
        measured=Measured(t)
        records,keys,waves=traces(t)
        held=measured.group=='out_tp'
        obs=measured.raw[held];key=encode(measured.keys[held]);ids=encode(keys)
        order=ids.argsort()
        pick=order[np.searchsorted(ids[order],key)]
        assert np.array_equal(keys[pick],measured.keys[held])
        for record,wave in zip(records,waves):
            record['target']=name
            record.update(metrics(wave[pick],obs))
            for f in (7500,7750,8000):
                mask=keys[pick,0]==f
                record[str(f)]=metrics(wave[pick][mask],obs[mask])['rel']
            paired_trace.append(record)
        frame=FRAMES[name]
        truth=nominal_fraction(name,N,WIDTH)
        rho=frame['epsilon']-1
        albums[t+'_ref']=rho*truth
        controls+=j(OUT/t/'physical_control.json')
        def material_metrics(x):
            return _voxel_metrics(x.astype(float),rho,truth,(WIDTH/N)**3)
        def calc_sections(x,who):
            for ax,coordinate in enumerate(frame['slices_mm']):
                frac,section,ground=_section(name,x,WIDTH,ax,coordinate)
                albums[t+f'_ref{ax}']=rho*frac
                albums[t+f'_line{ax}']=ground
                measures=_voxel_metrics(section,rho,frac,(WIDTH/N)**2)
                slices.append(dict(**who,axis='xyz'[ax],mm=coordinate,**measures))
        for a in HIST:
            p=ARCHIVE/t/a
            row=next(e for e in old if (e['view'],e['target'],e['arm'])==('iop_processed',name,a))
            s,tones=measured.score(p)
            for g in GROUPS:assert abs(s[g+'_rel']-float(row[g+'_rel_l2']))<1e-6
            with np.load(p/'material.npz') as z:x=z['epsilon_real'].astype(float)-1
            mat=material_metrics(x)
            assert abs(mat['real_contrast_relative_l2']-float(row['contrast_rel_l2']))<1e-5
            assert abs(mat['iou_in_box']-float(row['iou_volume']))<1e-5
            who=dict(target=name,phase='archive',arm=a)
            directions.extend(measured.directions(p,who))
            history.append(dict(**who,**mat,**s,wall=row['fit_elapsed_s'],fit=row['archived_training_rel_l2'],
                                fine48_rel=row['fine_out_tp_rel_l2'],fine_s=row['fine_seconds']))
            byfreq.extend([dict(**who,**rec) for rec in tones])
            albums[f'{t}_archive_{a}']=x
            calc_sections(x,who)
        for phase,(base,arms) in PHASES.items():
            for a in arms:
                who=dict(target=name,phase=phase,arm=a)
                p=base/t/a
                r=j(p/'receipt.json')
                with np.load(p/'sealed.npz') as z:x=z['chi'].astype(float);proposals=z['proposals']
                s,tones=measured.score(p)
                byfreq.extend([dict(**who,**rec) for rec in tones])
                best=r['best']
                directions.extend(measured.directions(p,who))
                row=dict(**who,**training(r,x,p),**s,**material_metrics(x))
                table.append(row)
                albums[f'{t}_{phase}_{a}']=x
                calc_sections(x,who)
                accepted=-1
                for e in r['history']:
                    if e['n']==24 and e.get('accepted'):accepted+=1
                    extra=material_metrics(proposals[e['id']]) if e['n']==24 and 'fit' in e else {}
                    if 'dE' in e:extra.update(dE_max=max(e['dE']),feedback_max=max(e['port_bounds']))
                    curves.append(dict(**who,accept_index=accepted,**flat(e),**extra))
                if phase=='first':
                    done=set()
                    for sub,e in time_points(r):
                        if e['id'] in done:continue
                        done.add(e['id'])
                        src=p if e['id']==best['id'] else base/t/sub
                        scores=s if src==p else measured.score(src)[0]
                        trajectory.append(dict(**who,point=sub.split('@')[1],id=e['id'],wall=e['wall'],
                                              fit=e['fit'],accepted=e['accepted'],final=e['id']==best['id'],
                                              **scores,**readout_info(src)))
                    if best['id'] not in done:
                        trajectory.append(dict(**who,point='final',id=best['id'],wall=best['wall'],fit=best['fit'],
                                               accepted=True,final=True,**s,**readout_info(p)))
                if a in FINE:
                    finep=OUT/'48'/phase/t/a
                    fc=j(finep/'receipt.json')
                    pred48,tones48=measured.score(finep,fine=True)
                    with np.load(finep/'prediction.npz') as f, np.load(p/'prediction.npz') as g:
                        lookup=encode(g['keys']);order=np.argsort(lookup)
                        ind=order[np.searchsorted(lookup[order],encode(f['keys']))]
                        assert np.array_equal(g['keys'][ind],f['keys'])
                        wave=g['waveform'][ind]
                        change=float(norm(f['waveform']-wave)/norm(wave))
                    fine.append(dict(**who,rel24=s['out_tp_rel'],rel48=pred48['out_tp_rel'],
                                     rms24=s['out_tp_rms'],rms48=pred48['out_tp_rms'],shift_over24=change,
                                     wall48=fc['wall'],residual48=max(h['original_vie_residual_max'] for h in fc['metadata']),
                                     **{str(z['f_MHz']):z['rel'] for z in tones48}))
                print(name,phase,a,*[round(row[k],6) for k in
                      ('fit','out_tp_rel','real_contrast_relative_l2','iou_in_box','wall')])
    for stem,rows in [('summary',table),('historical',history),('training',curves),('held_trajectory',trajectory),
                      ('slices',slices),('held_by_frequency',byfreq),('fine48',fine),('control',controls)]:
        write(stem,rows)
    np.savez_compressed(EVID/'materials.npz',**albums)
    paired=[]
    for phase in PHASES:
        for nm in ('TwoCubes','CubeSpheres'):
            lookup={e['arm']:e for e in table if e['target']==nm and e['phase']==phase}
            ref=next(e for e in history if e['target']==nm and e['arm']=='dbim_continuation')
            native=next(e for e in table if e['target']==nm and e['arm']=='Native' and e['phase']=='first')
            for arm,base in [('Port-Cayley','Cayley'),('Port-CIE','Soft-CIE')]:
                key=lookup[arm]
                for ident,other in [(base,lookup[base]),('LM',lookup['LM']),('Native',native),('archive',ref)]:
                    z=dict(target=nm,phase=phase,arm=arm,against=ident)
                    for k in ('fit','wall','out_tp_rel','out_pp_rel','cross_only_rel','in_pp_rel','in_tp_rel',
                              'real_contrast_relative_l2','inside_pure_real_permittivity_rmse',
                              'outside_pure_real_permittivity_rms_over_air','iou_in_box'):
                        z['delta_'+k]=float(key[k])-float(other[k]) if None not in (key[k],other[k]) else None
                    paired.append(z)
    write('paired',paired)
    write('matched_steps',paired_trace)
    write('directional_transfer',directions)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('status','check','score','development'))
    stage=parser.parse_args().stage
    if stage=='status':timing_only()
    elif stage=='check':check_all()
    elif stage=='development':development()
    elif stage=='score':scores()

