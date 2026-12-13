"""Active calibration, exp(+jωt); real 50 Ω. Inputs are dimensionless y=50Y and S."""
from common import *
from arrays import _tmtt_intrinsic as sp
from arrays.array_engine import fit as array_fit
import b_regime3_run as board_api
from branch_model import Local,band_gls,anchor_covariance
from calibration import _structured_seed,_general_seed,Chart,_pack,_embed,fit_chart
from bench import get_ideal
from simulate import loads_at, SIGMA, external_loads,HOLD,STATES
from functools import lru_cache
from time import perf_counter
from a_model import vf,mode_metrics
from witness import evidence
from scipy.special import softmax
from scipy.linalg import sqrtm
from dataclasses import dataclass
F=board_api.F
F_GHZ=F/1e9
@dataclass(frozen=True)
class Policy:
    sigma:float=1.e-4
    alpha_sweep:float=.001
    penalty:float=1.
    invalid_fraction:float=1/3
    max_order:int=16
    sensitivity:float=1.
DEFAULT=Policy()
@lru_cache(None)
def setup(n):
    return characterize(board_api.board(n))
def characterize(board):
    n=len(board['off'][0])//2
    known=loads_at(board,np.broadcast_to(np.eye(n),(len(board['off']),n,n)))
    return known,get_ideal(known),np.stack([board[k] for k in ['off','series','series_witness']],axis=1)
def small_chart(y,w,ideal=None):
    if ideal is None:ideal=y
    try:
        seed,_=_structured_seed(y,w,ideal);kind='struct'
    except (ValueError,np.linalg.LinAlgError):
        seed,_=_general_seed(y,w);kind='svd'
    m,diag,_=sp.gn(y,w,seed)
    diag.update(init=kind,defect=np.linalg.norm(m.T@sp.J(len(y[0]))@m+2*sp.J(len(y[0])))/(2*np.sqrt(len(m))))
    return Chart(*sp.matrix_chart(m)),m,diag
def full_chart(y,w):
    n=y.shape[-1];eye=np.eye(n)
    h=np.concatenate([np.hstack([np.kron(eye,l.T),np.eye(n*n),-np.kron(z,l.T),-np.kron(z,eye)]) for l,z in zip(y,w,strict=True)])
    _,s,v=np.linalg.svd(h,full_matrices=False)
    if s[-2]<1e-13*s[0]:raise ValueError('standards do not separate a projective chart')
    a,b,c,d=v[-1].conj().reshape(4,n,n)
    return np.block([[a,b],[c,d]]),dict(gap=s[-2]/s[0],ratio=s[-1]/s[-2])
def decode(m,w):
    a,b,c,d=sp.blocks(m)
    return np.linalg.solve(a-w@c,w@d-b)
def shared(loads,waves,target,*,heldloads=None,reciprocal=True,**opts):
    if reciprocal and waves.shape[-1]>4:
        return array_fit(loads,waves,target,heldloads=heldloads,**opts)
    if reciprocal:_,m,diag=small_chart(loads,waves)
    else:m,diag=(structure_full if waves.shape[-1]>4 else full_chart)(loads,waves)
    z=decode(m,target);d=z-decode(m,waves[0])
    diag.update(frame_cond=np.linalg.cond(m),train_pct=100*np.linalg.norm(sp.lft(m,loads)-waves)/np.linalg.norm(waves))
    return dict(delta_y=d,target_y=z,held_waves=None if heldloads is None else sp.lft(m,z+heldloads),M=m,diagnostics=diag)
def absolute(loads,waves,series_wave,r,**kw):
    if r<=0:raise ValueError('r must be positive and normalized by 50 ohms')
    data=shared(loads,waves,series_wave,**kw)
    h=-data['delta_y']
    data['y']=h/2+sqrtm(h@h/4+h/r)
    return data

def prepare(raw,fixture,policy,chart_method='sp',retry=False):
    n=raw.shape[-1];known,ideal,board=fixture
    prof=[]; diagnostics=[]
    for k in range(len(known)):
        if chart_method=='sp':
            chart,_,dg=small_chart(known[k],raw[:5,k],ideal[k])
        else:
            chart,a=fit_chart(known[k],raw[:5,k],ideal[k]);dg={'stop':str(a['success']),'defect':0}
        loc=Local(chart,board[k],np.stack([raw[6,k],np.zeros((n,n),complex)]))
        _,_,roots=loc.roots(mixed=True)
        prof.append((loc,roots));diagnostics.append(dg)
    d=n*(n+1);limit=max(len(roots) for _,roots in prof)
    valid=np.zeros((len(prof),limit),bool)
    mean=np.zeros((*valid.shape,d));L=np.zeros((*mean.shape,d))
    for k,(loc,roots) in enumerate(prof):
        anc=anchor_covariance(loc.chart,known[k],policy.sigma)
        for h,root in enumerate(roots):
            r,J=loc.rj(root.u)
            T=np.hstack([-J[d:]@np.linalg.pinv(J[:d],rcond=1.e-11),np.eye(d)])
            C=loc.raw_covariance(root.u,known[k],policy.sigma,chart_cov=anc)
            cov=T@C@T.T
            try:factor=np.linalg.cholesky(cov)
            except np.linalg.LinAlgError:
                if not retry:raise
                factor=np.linalg.cholesky(sym(cov))
                diagnostics[k].setdefault('symmetrized',[]).append(h)
            valid[k,h]=True;mean[k,h]=T@r;L[k,h]=np.linalg.inv(factor)
    return prof,dict(valid=valid,mean=mean,factor=L),diagnostics
def local_fit(prof,fixture,C,sigma):
    known,_,board=fixture
    out=[]
    for k,(base,roots) in enumerate(prof):
        loc=Local(base.chart,board[k],np.stack([base.waves[0],C[k]]))
        wi,_,score,_=loc.witness(roots,known[k],sigma)
        u,W,comp,sse=loc.refined(roots,known[k],sigma,covariance_reference=roots[wi].u)
        L=np.linalg.qr(W@loc.rj(u)[1],mode='r')
        out.append((loc,u,W,L,score,sse,comp))
    return out
def raw_score(front, Y):
    r = np.stack([W@_pack((loc.wave(u)-loc.waves)[...,*loc.upper])
                 for (loc,_,W,*_),u in zip(front,Y,strict=True)])
    return float(np.sum(r*r))


def x_predict(front, u, n):
    """Predict the three known extra loading challenges without their wave data."""
    known = setup(n)[0]
    result = []
    for name, added in external_loads(F,n).items():
        state = STATES.index(HOLD[name])
        a = []
        for k, (loc,*_) in enumerate(front):
            base = tuple(block[0] for block in loc.blocks)
            effective = _embed(base, u[k]+added[k])-_embed(base,u[k])
            a.append(loc.chart.apply(effective+known[k,state]))
        result.append(a)
    return np.array(result)


def criterion(poles,c,n,scale,gain=1.):
    modes=mode_metrics(poles,c,n,scale)
    for info in modes:
        center=info["center"]
        sharp=.45<=center<=4.05 and (info["q"]>80 or info["damping"]<.0125)
        info["reject"] = bool(info["q"]>400 or info["hnorm"]<gain*2.5e-4 or
                              (sharp and info["hnorm"]<gain*.005))
    return modes


def bank(front,valid,policy,f_ghz):
    """VF and PR trial kernel adapted from P8-v2 a_solve.fit."""
    start = perf_counter()
    chosen = [row for k,row in enumerate(front) if valid[k]]
    n = front[0][1].shape[0]
    y = np.array([r[1] for r in chosen])
    scale = float(np.median(np.linalg.norm(y,axis=(1,2))))
    y = y[:,*np.triu_indices(n)]
    R = np.array([r[3] for r in chosen])
    s = 1j*f_ghz[valid]
    N = R.shape[0]*2*R.shape[1]
    local_sse = float(sum(row[5] for row in chosen))
    pool, rows = [], []
    def trial(order, seed=None):
        t0 = perf_counter()
        row = dict(index=len(rows), order=order, failure="", pruned=seed is not None)
        try:
            if seed is None:
                poles, steps, refl = vf.relocate(s,y,order)
                row.update(vf_steps=steps, reflected=refl)
            else:
                poles = seed
            poles, c, T, status = vf.refine(s,y,R,poles)
            row.update(status)
            if not np.all(poles.real<0):
                raise ArithmeticError("unstable")
            final, stats = vf.repair(poles,c,n,T)
            row.update(stats)
            pred = vf.matrices(vf.basis(s,poles)@final,n)
            raw = raw_score(chosen,pred)
            k = c.size+order
            row.update(sse=raw,k=k,aicc=raw+2*k+2*k*(k+1)/(N-k-1),
                       bic=raw+k*np.log(N))
            if not np.isfinite(raw) or not stats["certified"]:
                raise ArithmeticError("numerical or PR certificate failed")
            modes = criterion(poles,final,n,scale,policy.sensitivity)
            row.update(modes=modes,admitted=not any(m["reject"] for m in modes))
            pool.append((row,poles,final,c))
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as err:
            row["failure"] = str(err)
        row["wall_s"] = perf_counter()-t0
        rows.append(row)

    def take(metric):
        return min((p for p in pool if metric=="aicc" or p[0]["admitted"]),
                   key=lambda p:p[0][metric],default=None)
    for order in range(policy.max_order+1):
        trial(order)
    top=take('aicc')
    if top and not top[0]['admitted']:
        keep=[p for p,m in zip(top[1],top[0]['modes'],strict=True) if not m['reject']]
        if keep:trial(sum(1+int(p.imag!=0) for p in keep),np.array(keep))
    feasible=[p for p in pool if p[0]['admitted']]
    if not feasible:raise ArithmeticError('no positive-real solution')
    models={}
    for i,(_,p,c,pre) in enumerate(feasible):
        models.update({f'p{i}':p,f'c{i}':c,f'u{i}':pre})
    models.update(n=n,sse=np.array([v[0]['sse'] for v in feasible]),klog=np.array([v[0]['k'] for v in feasible])*np.log(N),
        idx=np.array([v[0]['index'] for v in feasible]),orders=np.array([v[0]['order'] for v in feasible]))
    return models,dict(N=N,local_sse=local_sse,scale=scale,candidates=rows)
def weights(z,penalty=1.):
    return softmax(-.5*(z['sse']+penalty*z['klog']))
def evaluate(z,freq,penalty=1.,pre=False):
    n=int(z['n']);w=weights(z,penalty)
    return sum(u*vf.matrices(vf.basis(1j*np.atleast_1d(freq),z[f'p{i}'])@z[('u' if pre else 'c')+str(i)],n) for i,u in enumerate(w) if u>0.)
def downstream(wave,*,fixture=None,policy=DEFAULT,detect=True,profile=None,f_ghz=F_GHZ,chart_method='sp',controls=True,retry=False):
    start=tick(); n=len(wave[0,0])
    if fixture is None:fixture=setup(n)
    if wave.shape!=(8,len(f_ghz),n,n) or len(fixture[0])!=len(f_ghz):raise ValueError('expected five anchors, A, B, C on declared grid')
    prof,data,diag=profile or prepare(wave,fixture,policy,chart_method,retry)
    t1=tick()
    decision=evidence(data,wave[-1],policy.alpha_sweep,policy.sensitivity)
    t2=tick()
    valid=~(decision['absent']|decision['drop']) if detect else np.ones(len(f_ghz),bool)
    corrected=np.roll(wave[-1],int(decision['shift']),axis=0)*np.exp(-1j*decision['phase'][:,None,None]) if detect else wave[-1]
    arr=dict(**decision,keep=valid,frequency=f_ghz,defect=np.array([x['defect'] for x in diag]),anchor_cap=sum(x['stop']=='cap' for x in diag),
             repeat_rms=np.sqrt(np.mean(abs(wave[5]-wave[0])**2)))
    meta=dict(anchors=diag,profile_cached=profile is not None)
    if valid.mean()+1e-12<1-policy.invalid_fraction:
        return dict(**arr,status='reject',time=tick()-start),meta
    front=local_fit(prof,fixture,corrected,policy.sigma)
    t3=tick()
    if controls:
        ref=front if np.array_equal(corrected,wave[-1]) else local_fit(prof,fixture,wave[-1],policy.sigma)
        arr['local']=np.array([r[1] for r in ref])
        arr['band'],meta['steps'],meta['stop']=band_gls([r[0] for r in ref],arr['local'],[r[2] for r in ref])
    t4=tick()
    models,record=bank(front,valid,policy,f_ghz);arr.update(models)
    arr['q']=evaluate(arr,f_ghz,policy.penalty)
    arr['sse_mix']=raw_score([r for r,ok in zip(front,valid) if ok],arr['q'][valid])
    meta.update(record)
    t5=tick()
    if np.array_equal(f_ghz,F_GHZ) and fixture is setup(n):
        for method in ['q','local','band'] if controls else ['q']:arr[method+'_x']=x_predict(front,arr[method],n)
    arr.update(status='ok',time=tick()-start,ab_cost=t1-start,detect_cost=t2-t1,gls_cost=t3-t2,controls_cost=t4-t3,vf_cost=t5-t4)
    return arr,meta
def calibrate(mode='auto',**kwargs):
    """Router uses the declared measurement contract, never an inferred parasitic label."""
    return {'additive':additive,'auto':automatic,'shared':shared,'absolute':absolute,'downstream':downstream}[mode](**kwargs)

def structure_full(y,w):
    """General nonreciprocal chart in cubic work for exact OFF, g, 2g, unique label, connected bridge."""
    from scipy.optimize import linear_sum_assignment
    n=len(w[0]);eye=np.eye(n)
    g=y[1,0,0];B=y[-1];labels=np.diag(y[3])
    if not (len(y)==5 and np.allclose(y[:3],np.arange(3)[:,None,None]*g*eye) and np.allclose(y[3],np.diag(labels)) and len(np.unique(labels))==n):
        raise ValueError('use a separated single label and two scalar standards for the GL structured solver')
    d=w[1:]-w[0];i1,i2=np.linalg.inv(d[:2])
    P=(i1-i2)*2*g;T=i1-P/g
    def similar(delta):return P@delta@np.linalg.inv(eye-T@delta)
    v,V=np.linalg.eig(similar(d[2]));perm=linear_sum_assignment(abs(labels[:,None]-v[None,:]))[1];V=V[:,perm]
    b=np.linalg.solve(V,similar(d[-1])@V)
    i,j=np.nonzero(abs(B-np.diag(np.diag(B)))>1e-13)
    # Solve b D = D B on the known support, both directions included.
    eq=b[i,j,None]*eye[j]-B[i,j,None]*eye[i]
    _,sig,Vh=np.linalg.svd(eq,full_matrices=False)
    if len(sig)<n or sig[-2]<1e-12*sig[0]:raise ArithmeticError('disconnected scale graph')
    a=Vh[-1].conj()
    E=V*a;L=np.linalg.solve(P,E);C=T@L
    M=np.block([[L+w[0]@C,w[0]@E],[C,E]])
    return M,dict(scale_gap=sig[-2]/sig[0],scale_spread=max(abs(a))/min(abs(a)))

def reciprocity_test(w,sigma=DEFAULT.sigma,alpha=DEFAULT.alpha_sweep):
    """Circular independent complex entries, RMS sigma. A symmetry test, not a reciprocity proof."""
    from scipy.stats import chi2
    n=len(w[0]);value=float(np.linalg.norm(w-swap(w))**2/(2*sigma*sigma))
    return value,float(chi2.isf(alpha,len(w)*n*(n-1)))

def repeat_test(wave,policy=DEFAULT):
    from scipy.stats import chi2
    n=wave.shape[-1];d=n*(n+1)
    return bool((norm(wave[5]-wave[0])**2/policy.sigma**2).max()>chi2.isf(policy.alpha_sweep/len(wave[0]),d))

def automatic(*,policy=DEFAULT,**kw):
    """Dispatch using instrument metadata. Post-study issue flags leave the original fit intact."""
    if 'wave' in kw:
        if kw.get('series_arms') is not None:
            from scalable import resolve
            return resolve(policy=policy,**kw)
        kw.setdefault('retry',True)
        try:
            a,d=downstream(policy=policy,**kw)
        except (np.linalg.LinAlgError,ArithmeticError) as exc:
            return dict(issue=False,status='numerical_reject'),dict(exception=repr(exc))
        bad=repeat_test(kw['wave'],policy)
        a.update(repeat_alarm=bad,issue=bool(not bad and a['status']=='ok' and a['sse_mix']<=2*d['N']))
        return a,d
    w=kw['waves']
    target=kw['series_wave'] if 'series_wave' in kw else kw['target']
    v,cut=reciprocity_test(np.concatenate([w,target[None]]),policy.sigma,policy.alpha_sweep)
    rec=kw.pop('reciprocal',v<=cut)
    if rec:
        for k in ('waves','target','series_wave'):
            if k in kw:kw[k]=sym(kw[k])
    a=(absolute if 'series_wave' in kw else shared)(reciprocal=rec,**kw)
    a['diagnostics'].update(used_reciprocal=bool(rec),asymmetry=v,cut=cut)
    return a

def additive(*,waves,g=None):
    """Two states OFF,g, three OFF,g,2g or four OFF,A,B,A+B. Returns normalized admittance."""
    from scipy.linalg import sqrtm
    z=cy(np.asarray(waves));h=z[0]-z[1:]
    inv=np.linalg.inv
    if len(z)==2 and g is not None and g>0:
        t=h[0]
        u=inv(t/2+sqrtm(t@t/4+t/g))
    elif len(z)==3:u=2*inv(h[1])-inv(h[0])
    elif len(z)==4:u=2*inv(h[2])-(inv(h[0])+inv(h[1]))/2
    else:raise ValueError('OFF,g with g>0 or OFF,g,2g or OFF,A,B,A+B')
    return dict(y=u)
