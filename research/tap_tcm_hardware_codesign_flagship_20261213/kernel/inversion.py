"""Nonlinear measured-wave least squares. Acquisition, fit and offline scoring are separate."""
import argparse
from scipy.optimize import least_squares
from fixtures import *
from math import lcm

def setup():
    return json.loads((OUT/'fixtures.json').read_text())
def model(name,tag):
    src='mixed' if name=='trim' else name
    z,e,g=get(src,tag.split('_')[0])
    if tag.endswith('_cal'):z=get(src,'main')[0]
    return z,e,g
def upper(s):
    return s[:,U[0],U[1]].ravel()
def hold(z,d):
    idx=perm(d['active'])[4:]
    return all_s(z,d['tune'])[np.ix_(idx,idx)][np.triu_indices(8)]
def extract():
    src=ROOT.parents[1]/'.artifacts/port_maxwell_info_cavity_codesign_20261210/inverse/near_v61'
    a=np.load(src/'legal.npz'); b=np.load(src/'sealed.npz')
    np.testing.assert_array_equal(a['p4_code'],CODES)
    np.savez_compressed(OUT/'parents.npz',objects=a['objects'],truth=b['truth'],fine=b['truth_fine'],names=b['names'])
def acquire():
    a=np.load(OUT/'parents.npz')
    rng=np.random.default_rng(6121206)
    def noise(n):return SIG*(rng.standard_normal((6,n))+1j*rng.standard_normal((6,n)))
    noise1=noise(len(CODES)*10); noise2=noise(36)
    rows=[]
    for name,d in setup().items():
        m=model(name,'ref'); ref=hold(m[0],d)
        t=time.perf_counter();c=time.process_time()
        tr=[];te=[];zs=[];ranks=[];fmax=[];waves=[];spec=[]
        for x in a['truth']:
            z,e=material(*m,x.ravel())
            s,i=network(z,*oper(d))
            sv=spectrum(jac(hfields(e,i)))
            ranks.append(int(sum(sv>=1)));spec.append(sv)
            tr.append(upper(s)); te.append(hold(z,d));zs.append(z)
            fmax.append(max(la.svdvals(all_s(z,d['tune']))[0],max(la.svdvals(v)[0] for v in s)))
        blank=upper(network(m[0],*oper(d))[0])
        np.savez(OUT/f'{name}_legal.npz',y=np.array(tr)+noise1,blank=blank,emptyZ=m[0],ids=a['objects'])
        np.savez(OUT/f'{name}_score.npz',target=tr,held=te,raw=te+noise2,held_empty=ref,z=zs,spectra=spec)
        rows.append(dict(arm=name,sec=time.perf_counter()-t,cpu=time.process_time()-c,peak_MiB=rss(),
                    Smax=max(fmax),rank_med=float(np.median(ranks)),rank_min=min(ranks),rank_max=max(ranks),
                    target_dB=db(np.median([rms(v-blank) for v in tr]))))
        print(rows[-1],flush=True)
    table(OUT/'acquired.csv',rows)

def prior(n):
    eye=np.eye(n**3)
    edges=np.arange(n**3).reshape([n]*3)
    return np.concatenate([eye/.75]+[(eye[np.take(edges,range(1,n),axis=i).ravel()]-
                                     eye[np.take(edges,range(n-1),axis=i).ravel()])/.55 for i in range(3)])
def fit_one(m,d,y,limit=30):
    n=round((len(m[1])/3)**(1/3))
    b=prior(n);memo={}
    def evaluate(x):
        if 'x' not in memo or not np.array_equal(memo['x'],x):
            s,j=predict(m,x,*oper(d),True)
            memo.update(x=x.copy(),f=np.r_[real(upper(s)-y)/SIG,b@x],J=np.vstack([real(j)/SIG,b]))
        return memo
    opt=least_squares(lambda x:evaluate(x)['f'],np.full(n**3,.12),jac=lambda x:evaluate(x)['J'],
                      bounds=(0,4),ftol=1e-7,xtol=1e-7,gtol=1e-7,max_nfev=limit)
    # Re-solve the original port equation at the returned iterate.
    z,ec=material(*m,opt.x)
    s,i=network(z,*oper(d))
    pred=upper(s)
    fr=real(pred-y)
    assert abs(opt.cost*2-(fr@fr/SIG**2+la.norm(b@opt.x)**2))<1.e-6*max(1,opt.cost)
    return opt,pred,hold(z,d),la.svdvals(all_s(z,d['tune']))[0]
def tags(d):
    return ['main','rough','rough_cal']+([] if d['g']['closed'] else ['pt','pt_cal'])
def fit():
    tasks=[(name,tag,d) for name,d in setup().items() for tag in tags(d)]
    costs=[]
    for idx in range(6):
        for name,tag,d in tasks[idx:]+tasks[:idx]:
            a=np.load(OUT/f'{name}_legal.npz')
            m=model(name,tag)
            t=time.perf_counter();c=time.process_time()
            opt,pred,held,largest=fit_one(m,d,a['y'][idx])
            record=dict(arm=name,method=tag,id=idx+1,wall_s=time.perf_counter()-t,cpu_s=time.process_time()-c,
                 peak_MiB=rss(),nfev=opt.nfev,status=opt.status,reason=opt.message,cost=opt.cost,
                 optimality=opt.optimality,smax=largest)
            costs.append(record)
            np.savez(SCR/f'fit_{name}_{tag}_{idx}.npz',x=opt.x,pred=pred,held=held)
            print(name,tag,idx,opt.nfev,opt.status,round(record['wall_s'],3),flush=True)
        table(OUT/'fit_log.csv',costs)
    for name,tag,d in tasks:
        arr=[np.load(SCR/f'fit_{name}_{tag}_{i}.npz') for i in range(6)]
        np.savez_compressed(OUT/f'{name}_{tag}_pred.npz',**{k:np.stack([a[k] for a in arr]) for k in ['x','pred','held']})

def resample(x,n):
    # exact overlaps for a piecewise constant cube
    src=x.shape[0]; size=lcm(src,n)
    a=np.eye(src)[np.arange(size)*src//size].reshape(n,-1,src).mean(1)
    return np.einsum('ij,km,ln,jmn->ikl',a,a,a,x,optimize=True)
def geometry(x,ref):
    # comparable piecewise constant fields on the common refinement
    n=lcm(x.shape[0],ref.shape[0])
    def up(a):
        i=np.arange(n)*a.shape[0]//n
        return a[np.ix_(i,i,i)]
    a,b=up(x),up(ref)
    mask=b>=.30; support=a>=.30
    return dict(rel=rel(a,b),inside=rel(a[mask],b[mask]),bg_rms=rms((a-b)[~mask]),
                volume=support.sum()/mask.sum(),IoU=(support&mask).sum()/(support|mask).sum())
def score():
    a=np.load(OUT/'parents.npz')
    rows=[];summary=[];empty=[];forward=[]
    for name,d in setup().items():
        legal=np.load(OUT/f'{name}_legal.npz')
        data=np.load(OUT/f'{name}_score.npz')
        z0=legal['emptyZ'];s0=all_s(z0,d['tune'])
        off=~np.eye(12,dtype=bool)
        for tag in tags(d):
            rec=np.load(OUT/f'{name}_{tag}_pred.npz')
            m=model(name,tag)
            sp=all_s(m[0],d['tune'])
            blank=upper(network(m[0],*oper(d))[0])
            empty.append(dict(arm=name,method=tag,max_coupling=db(abs(s0[off]).max()),
                 blank_S=rel(sp,s0),S_ij=rel(sp[off],s0[off]),blank_train=rel(blank,legal['blank']),
                 peakS=la.svdvals(sp)[0],minR=la.eigvalsh(m[0].real)[0]))
            for idx,fine in enumerate(a['fine']):
                x=rec['x'][idx].reshape((5,)*3);pred=rec['pred'][idx];held=rec['held'][idx]
                h=data['held'][idx];hb=data['held_empty']
                y=data['target'][idx];yb=legal['blank']
                rows.append(dict(arm=name,method=tag,id=idx+1,**geometry(x,fine),
                     train=rms(pred-legal['y'][idx])/(np.sqrt(2)*SIG),wave=rel(pred,y),target_rel=rel(pred-yb,y-yb),
                     held_raw=rms(held-data['raw'][idx])/(np.sqrt(2)*SIG),held_rel=rel(held-hb,h-hb),
                     held_rms=rms(held-h),held_signal=rms(h-hb),target_rms=rms(y-yb),
                     rank=int(sum(data['spectra'][idx]>=1))))
                z,_=material(*m,resample(fine,5).ravel())
                st=all_s(data['z'][idx],d['tune']);ss=all_s(z,d['tune'])
                tx=upper(network(z,*oper(d))[0])
                forward.append(dict(arm=name,method=tag,id=idx+1,S=rel(ss,st),Sij=rel(ss[off],st[off]),
                    dS=rel(ss-sp,st-s0),loaded=rel(tx,y),d_loaded=rel(tx-blank,y-yb),maxS=la.svdvals(ss)[0]))
            recent=rows[-6:]
            summary.append(dict(arm=name,method=tag,**{k:float(np.median([r[k] for r in recent]))
                  for k in recent[0] if k not in ['arm','method','id']}))
    for key,output in [('scores',rows),('medians',summary),('empty',empty),('forward',forward)]:
        table(OUT/(key+'.csv'),output)
    for r in summary: print(r['arm'],r['method'],*[round(r[k],4) for k in ['rel','inside','bg_rms','held_rel','held_raw']])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['extract','acquire','fit','score'])
    globals()[p.parse_args().action]()
