"""C2. Same per-reading time, archived noise on first use, paired schedules."""
from rfcore import *
from scipy.linalg import expm
import itertools
LEVELS=[0,.003,.01,.03,.1,.3,1,3,10]
MODES=['common','independent','coupled','locked']
seq=list(range(6))
ORDERS={'single':seq,'interlace':[2,3,0,5,4,1],'reference':[0,1,0,2,0,3,0,4,0,5,0,0],
        'repeat':seq*2,'window':seq*2,'reverse':seq+seq[::-1]}
def capture(clean,noise,order,mode,angle):
    ix=np.array(order);i=np.arange(len(ix))
    rank=(np.cumsum(ix[None,:]==ix[:,None],axis=1).diagonal()-1)
    # Symmetric unitary transmission on both passes, unknown to the fit.
    rates={'common':np.eye(2),'independent':np.diag([1,-.63]),'coupled':np.array([[0.,1],[1,0]]),'locked':np.array([[0.,1],[1,0]])}
    x=(i-np.mean(i))/5 if mode!='locked' else np.array([0.,.45,-.32,.15,1.,-.72])[ix]
    T=np.stack([expm(-1j*np.deg2rad(angle)*s*rates[mode]) for s in x])
    return T@clean[:,ix]@t(T)+noise[rank,:,ix].swapaxes(0,1)
def compress(order,method,z):
    order=np.array(order)
    if len(order)==6:return z[:,np.argsort(order)]
    if method=='reference':
        jj=np.where(order==0)[0]
        obs=np.diagonal(z[:,jj],axis1=-2,axis2=-1)
        a=np.unwrap(np.angle(obs),axis=1)*.5
        mid=a[:,2]*.25+.75*a[:,3]
        b=np.stack([np.interp(np.arange(len(order)),jj,x) for x in a.transpose(0,2,1).reshape(-1,len(jj))])
        d=np.exp(-1j*(b.reshape(len(z),2,-1).transpose(0,2,1)-mid[:,None]))
        z=z*d[...,None]*d[...,None,:]
    result=[]
    for j in range(6):
        ix=np.flatnonzero(order==j)
        if method=='window':
            # Two visits bracketing half epoch, equivalent to sliding the six-state cycle.
            f=(5.5-ix[0])/(ix[1]-ix[0])
            result.append((1-f)*z[:,ix[0]]+f*z[:,ix[1]])
        else:result.append(z[:,ix].mean(axis=1))
    return np.stack(result,axis=1)
def fit(z,order,method,hold):
    w=compress(order,method,z)
    M=chart(standards(2),w[:,:5])
    h=sym(decode(M,sym(w[:,0]))-decode(M,sym(w[:,5])))
    u=recover(h,.65)
    held=wave(M,series(u,.34)+hold-u)
    resid=norm(wave(M[:,None],standards(2))-sym(w[:,:5]))
    return u,held,np.mean(resid**2,axis=1)**.5
def batches():
    for k,key in enumerate(KEYS):
        rng=np.random.default_rng(11261+k)
        x=unpack(D/'seeds'/(key+'.npz'))
        e=x['e6'];noise=(rng.standard_normal((7,*e.shape))+1j*rng.standard_normal((7,*e.shape)))*1e-4/np.sqrt(2)
        noise[0]=e
        save(D/'seeds'/(key+'_repeat.npz'),e=noise)
        for mode,lev in itertools.product(MODES,LEVELS):
            tag=f'c2_{key}_{mode}_{lev:g}'
            p={}
            for method,order in ORDERS.items():
                if method!='window':p[method]=capture(x['clean'],noise,order,mode,lev)
            save(D/'legal'/(tag+'.npz'),**p,hold=x['hold'])
            yield tag,key,mode,lev
def run():
    rows=[]
    for tag,key,mo,lev in batches():
        p=unpack(D/'legal'/(tag+'.npz'));out={}
        for method,order in ORDERS.items():
            ts=tick()
            pred,h,r=fit(p['repeat' if method=='window' else method],order,method,p['hold'])
            wall,cpu=tick()-ts
            out[method]=np.stack([pred,h]);out[method+'_train']=r
            rows.append(dict(id=tag,method=method,key=key,mode=mo,degree=lev,reads=len(order),wall=wall,cpu=cpu,train=np.median(r)))
        save(D/'pred'/(tag+'.npz'),**out)
        if mo=='locked' and lev==10:print(key,flush=True)
    (D/'c2_locked.json').write_text(json.dumps(rows))
    score()
def score():
    rows=json.loads((D/'c2_locked.json').read_text());tag=''
    for a in rows:
        if tag!=a['id']:
            tag=a['id'];p=unpack(D/'pred'/(tag+'.npz'));t0=unpack(D/'truth'/(a['key']+'.npz'))
        u,h=p[a['method']]
        a.update(scores(u,t0['q'],h,t0['hold']))
        a['pass']=int(a['med']<=1.5 and a['wave_med']<=1)
    write('drift.csv',rows)
    bounds=[]
    for key,mo,method in itertools.product(KEYS,MODES,ORDERS):
        a=[r for r in rows if (r['key'],r['mode'],r['method'])==(key,mo,method)]
        stop=next((j for j,r in enumerate(a) if not r['pass']),len(a))
        b=a[0];good=a[stop-1]['degree'] if stop else None;bad=a[stop]['degree'] if stop<len(a) else None
        bounds.append(dict(key=key,mode=mo,method=method,reads=b['reads'],zero=b['med'],last=good,first_bad=bad,
                pass_after=sum(r['pass'] for r in a[stop:]),deg_sec_7ms=None if good==None or mo=='locked' else good/.035,
                span_ms_at_1deg_sec=None if good==None or mo=='locked' else 200*good*(b['reads']-1)))
    write('limits.csv',bounds)
if __name__=='__main__':
    run()
