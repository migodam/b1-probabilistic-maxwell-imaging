"""No-label deletion audit. A separate postprocessor, never used for reconstruction."""
from active import *
import zipfile
from scipy.ndimage import binary_erosion
from scipy.special import log_ndtr

def full_wave(st):
    return np.array([coded(a,b) for a,b in zip(st.scattering,design()[0])])
def mask_and_site(x):
    mask=binary_erosion((x>=.3).reshape(24,24,24),iterations=1).ravel()&(x>=.60)
    if not mask.any():return -1,np.zeros(0,int)
    ix=int(np.argmax(np.where(mask,x,-1.)))
    active=(x>=.30)
    active[ix]=False
    return ix,np.flatnonzero(active)
def dist(u,v,sig,tri=True):
    z=take_upper(u-v) if tri else u-v
    return float(np.linalg.norm(z.ravel())/sig)

@torch.inference_mode()
def one(file,folder):
    name=file.stem
    start,core=clock(),cpu()
    with np.load(file,allow_pickle=False) as z:
        assert set(z.files)=={'material','sigma'}
        x=z['material'].ravel();sigma=float(z['sigma'])
    i,a=mask_and_site(x)
    log=dict(case=name,position=i,active=len(a),sigma=sigma,device=system('cuda'),trials=[])
    arrays=dict(baseline=x.reshape(24,24,24))
    if i>=0:
        eng=Open(np.zeros((4,24,4,4),complex),sigma,24,identity_volume);eng.checked=False
        base=state24(eng,x)
        raw=full_wave(base)
        eng.y=raw
        base.r=np.zeros_like(base.r)
        hole=x.copy();hole[i]=0.
        state=state24(eng,hole)
        lo=np.maximum(0.,x[a]-.30);hi=np.minimum(5.5,x[a]+.30)
        hist=[hole.copy()]
        D0=float(np.linalg.norm(state.r)*S70/sigma)
        log.update(initial_D=D0,peak=float(x[i]),eligible=True)
        for k in range(3):
            tick=clock();before=float(state.r@state.r)
            G,r,extra=compressed(state,eng,'cuda')
            g=G.index_select(1,tensor(a))
            current=state.x.copy()
            mu=1e-4*float((g*g).sum())/len(a)
            d,info=dual_box(g,r,tensor(current[a]),tensor(current[a]),
                             tensor(np.full(len(a),mu)),tensor(lo),tensor(hi))
            cand=[]
            for scale in [1.,.5]:
                z=current.copy();z[a]=np.clip(current[a]+scale*d,lo,hi)
                pred=float((state.r@state.r)+2*(r@(g@tensor(scale*d)))+(g@tensor(scale*d)).square().sum())
                trial=state24(eng,z)
                v=float(trial.r@trial.r)
                cand.append(dict(scale=scale,predicted=pred,actual=v,pde=trial.pde,accepted=bool(v<before)))
                if v<before:state=trial;break
            log['trials'].append(dict(k=k,r0=before,attempts=cand,mu=mu,seconds=clock()-tick,
                           D=float(np.linalg.norm(state.r)*S70/sigma),**extra,**info))
            hist.append(state.x.copy())
        assert state.x[i]==0. and np.max(np.abs(x[a]-state.x[a]))<=.30+1.e-12
        assert np.count_nonzero(np.delete((x<.30)&(state.x!=x),i))==0
        # This material is fixed before any holdout geometry is used to form predictions.
        primary=full_wave(state)
        D=dist(primary,raw,sigma)
        decision=clock()
        check=Open(raw,sigma,24,identity_volume)
        first=state24(check,x)
        check.cache=[None]*4
        second=state24(check,state.x)
        first_fit=full_wave(first)
        second_fit=full_wave(second)
        verify=dist(first_fit,second_fit,sigma)
        dir_diff=dist(second_fit-first_fit,primary-raw,sigma)
        primary_alert=bool(D<=1.)
        confirmed=bool(max(D,verify)<=1.)
        verified=clock()
        base_fore,base_cost=read_native(base,eng,'cuda')
        alt_fore,alt_cost=read_native(state,eng,'cuda')
        arrays.update(history=np.array(hist).reshape(-1,24,24,24),active=a)
        for p,rec in [('single',base_fore),('hole',alt_fore)]:
            for key in ['fit','h1','h2']:arrays[p+'_'+key]=rec[key]
        log.update(distance=D,independent_D=verify,max_attempt_D=max(D,verify),
             warning=primary_alert,warning_repeat=confirmed,difference_D=dir_diff,verified_s=verified-start,
             secondary_warning=bool(D<=3.29),disagreement=bool(primary_alert!=(verify<=1.)),p_equal_alt=float(np.exp(log_ndtr(-D/2))),
             log10_p=float(log_ndtr(-D/2)/np.log(10.)),
             charged_s=decision-start,base=base_cost,alternative=alt_cost,
             pde=max([q['error'] for q in eng.audit+check.audit]+[a['readout_error'] for a in [base_cost,alt_cost]]),
             audits=eng.audit,checks=check.audit,affected_max=float(abs(x[a]-state.x[a]).max()),
             rel_other=rel(state.x[a],x[a]))
    else:log.update(eligible=False,charged_s=clock()-start)
    write_npz(folder/(name+'.npz'),**arrays)
    log.update(total_s=clock()-start,cpu_s=cpu()-core)
    write_json(folder/(name+'.json'),log)
    print('closed',name,round(log['total_s'],4),flush=True)
def main():
    setup('cuda')
    folder=root6/'audits';folder.mkdir(parents=True,exist_ok=True)
    paths=sorted((root6/'diagnostic_input').glob('*.npz'))
    assert len(paths)>0
    for p in paths:
        if not (folder/(p.stem+'.json')).exists():one(p,folder)
        with zipfile.ZipFile('results.part','w',zipfile.ZIP_DEFLATED,compresslevel=1) as zz:
            for f in sorted(folder.glob('*')):
                if f.suffix in ['.npz','.json']:zz.write(f,f.name)
        Path('results.part').replace('results.zip')
if __name__=='__main__':main()
