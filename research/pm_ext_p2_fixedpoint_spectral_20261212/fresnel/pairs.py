"""A paired prefix check against variable CPU availability, frozen before scoring."""
from physics import *
from evaluate import csvwrite,EVID
from fresnel_geometry_score import TARGETS as NAMES,FRAMES,nominal_fraction,_voxel_metrics

def predict_oot(t,idx,x):
    # Public target prediction keys at three unseen frequencies, TP rows only.
    cal=Calibration.load(ONLINE/'calibration.json')
    with np.load(ONLINE/f'{t}_predict_keys.npz') as z: keys=z['keys']
    wanted=(keys[:,0]>=7500)&(keys[:,4]==1)
    wave=np.zeros(len(keys),complex)
    auditmax=0
    for f in (7500,7750,8000):
        select=keys[:,0]==f
        with np.load(OUT/t/f'held_operators/{f}.npz') as z:b=S(**dict(z))
        j,r=exact(b.g,x,b.rx.T)
        auditmax=max(r,auditmax)
        phys=b.scale*(j.T@b.tx.T)[b.rec,b.src]
        direct,paired=np.split(phys[b.inverse],2)
        wave[select]=cal.by_frequency[f].map_wave(direct,keys[select,4],paired)
    with np.load(OLD/'scorer_raw'/f'{t}_held.npz') as z:
        goal=z['group']=='out_tp'
        rr={tuple(key):idx for idx,key in enumerate(z['keys'][goal])}
        y=z['iop_scatter'][goal][[rr[tuple(key)] for key in keys[wanted]]]
        assert len(rr)==len(y)==6561
    return dict(out_tp=float(norm(wave[wanted]-y)/norm(y)),resid=auditmax,n=len(y))

def pairs():
    assert (EVID/'summary.csv').is_file()
    rows=[];costs=[];direct=[]
    for t in TARGETS:
        nm=NAMES[t]; frac=nominal_fraction(nm,N,L*1e3)
        def load(arm):
            base=OUT/t/arm
            with np.load(base/'sealed.npz') as z:
                idx=z['idx'];xs=z['proposals']
            r=json.loads((base/'receipt.json').read_text())
            trials=[h for h in r['history'] if h['kind']=='audit' and h['accepted']]
            return idx,xs,trials
        for arm in ARMS:
            idx,xs,trials=load(arm)
            for budget in (30,60,120,210):
                best=next((h for h in reversed(trials) if h['wall']<=budget),None)
                costs.append(dict(target=nm,arm=arm,budget_s=budget,fit=best['fit'] if best else 1.,
                                  step=best['step'] if best else 0,wall=best['wall'] if best else 0.))
        for base,port in (('CIE','PS-CIE'),('DR','Port-DR')):
            i,x,a=load(base);j,y,b=load(port)
            assert np.array_equal(i,j)
            assert np.linalg.norm(x[0]-y[0])<1e-9
            k=min(len(a),len(b))
            assert k>0
            for arm,trials,xx in ((base,a,x),(port,b,y)):
                for count in sorted({min(2,k),k}):
                    trial=trials[count-1]
                    value=xx[trial['array']]
                    chi=np.zeros(N**3);chi[i]=value
                    m=_voxel_metrics(chi.reshape((N,)*3),FRAMES[nm]['epsilon']-1,frac,(1e3*L/N)**3)
                    rows.append(dict(target=nm,arm=arm,paired_accepted=count,largest_common=k,
                                     train=trial['fit'],wall=trial['wall'],cpu=trial['cpu'],
                                     **predict_oot(t,i,value),chi=m['real_contrast_relative_l2'],
                                     iou=m['iou_in_box']))
        audits={}
        for arm in ('CIE-I','PS-CIE-I'):
            ledger=json.loads((OUT/t/arm/'receipt.json').read_text())['history']
            audits[arm]={h['step']:h for h in ledger if h['kind']=='audit' and h['wall']<=CAP}
        last=max(set(audits['CIE-I'])&set(audits['PS-CIE-I']))
        for k in sorted({last,1}):
            reference=None
            for arm in ('CIE-I','PS-CIE-I'):
                idx,xs,_=load(arm)
                h=min((h for it,h in audits[arm].items() if it<=k),key=lambda h:h['fit'])
                x=xs[h['array']]
                if reference is None:reference=x
                relative=float(norm(x-reference)/norm(reference))
                chi=np.zeros(N**3);chi[idx]=x
                m=_voxel_metrics(chi.reshape((N,)*3),FRAMES[nm]['epsilon']-1,frac,(1e3*L/N)**3)
                direct.append(dict(target=nm,arm=arm,change_from_open_relative=relative,max_step=k,selected_step=h['step'],train=h['fit'],
                                   wall=audits[arm][k]['wall'],cpu=audits[arm][k]['cpu'],
                                   **predict_oot(t,idx,x),chi=m['real_contrast_relative_l2'],iou=m['iou_in_box']))
    csvwrite('paired_steps.csv',rows);csvwrite('paired_time.csv',costs)
    csvwrite('paired_cie.csv',direct)
if __name__=='__main__':pairs()
