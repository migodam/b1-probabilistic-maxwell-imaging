"""Independent standard kits on the same two-port front end and DUT. No inaccessible internal S in a fit."""
from sources import *
import skrf as rf
from skrf.calibration import SOLT, TRL, EightTerm, SixteenTerm
import warnings,traceback
def shunts(n):
    I=np.eye(n);L=np.zeros((n,n))
    for i,j in ct.ring_edges(n):
        v=I[i]-I[j];L+=np.outer(v,v)
    return np.array([0*I,.58*I,1.16*I,np.diag(np.linspace(.21,1.37,n)),.48*I+.47*L],complex)
def make_nonrec(fe):
    # Direction-dependent gain/phase. Two matched forward attenuators, outputs toward p.
    n=len(fe[0])//2
    out=fe.copy()
    out[:,n:,:]*=(np.linspace(.65,.94,n)*np.exp(1j*np.deg2rad(np.linspace(26,-13,n))))[None,:,None]
    return out
def acquire(key,condition):
    f,original=record(key);idx=sample(f,key);h=f[idx];orig=original[idx]
    rng=np.random.default_rng(131202)
    def add(s):
        return s+SIGMA/np.sqrt(2)*(rng.normal(size=s.shape)+1j*rng.normal(size=s.shape))
    n=2;I=np.eye(2);t=np.array([[0.,1],[1,0]])
    load=shunts(2);base=np.broadcast_to(np.array([[1.,-.13],[-.13,.85]],complex),(len(h),2,2))
    old=ct.feed(h,2,0)
    front=wires(key,h,idx)
    if condition=='directional':front=make_nonrec(front)
    target=sym(orig) if condition!='raw' else orig
    q=cy(target)
    uncoupled=[-I,I,0*I,t,np.diag([1,-1]),np.diag([-1,0]),np.diag([0,1])]
    # Thru, double short and one physical delay selected per band; theta in (0,pi).
    line=np.exp(-1j*np.pi*h/(h[0]+h[-1]))
    sol=np.stack([np.broadcast_to(a,base.shape) for a in uncoupled]+[line[:,None,None]*t])
    meas=cascade_s(front,sol)
    drift=cascade_s(old,sol)
    cal=add(meas);stale=add(drift)
    bg=add(cascade_s(front,cy(base+load[:,None])))
    w=add(cascade_s(front,target))
    absolute_w=add(cascade_s(front,cy(q+load[:,None])))
    v=add(cascade_s(front,cy(np.linalg.inv(np.linalg.inv(q)+.65*I))))
    hold=external_loads(h,2)['X3']
    held=cascade_s(front,cy(q+hold))
    return dict(f=h,sol=sol,old=old,cal=cal,stale=stale,leaky=meas,bg=bg,w=w,loads=load,absolute_w=absolute_w,v=v,hold=hold),dict(target=target,q=q,base=base,front=front,held=held)
def pod(reference,y):
    # Per-port, reciprocal SOL refresh. Use only self terms and the old propagation sign.
    z=np.diagonal(y[:3],axis1=-2,axis2=-1)
    d=z[2];neg=z[0]-d;pos=z[1]-d
    sm=(pos+neg)/(pos-neg)
    k=np.sqrt(pos*(1-sm));prior=np.diagonal(reference[:,:2,2:],axis1=-2,axis2=-1)
    k*=np.where((k*prior.conj()).real<0,-1,1)
    out=np.zeros_like(reference)
    for j in range(2):
        out[:,j,j]=d[:,j];out[:,2+j,2+j]=sm[:,j];out[:,j,j+2]=out[:,j+2,j]=k[:,j]
    return out
KITS={'stale-SOLT':(SOLT,[0,1,2,3]),'stale-TRL':(TRL,[3,0,7]),'fresh-SOLT':(SOLT,[0,1,2,3]),
       'fresh-TRL':(TRL,[3,0,7]),'8-term':(EightTerm,[0,1,2,3]),'16-term':(SixteenTerm,list(range(7))),
       'leaky-SOLT':(SixteenTerm,list(range(7)))}
def run_kit(method,z):
    bg=z['bg'][0];w=z['w'];h=z['hold'];f=z['f']
    if method=='CalPod-style':
        fr=pod(z['old'],z['cal'])
        decode_y=lambda w:cy(deembed_s(fr,w))
        q,b=map(decode_y,[w,bg]);return dict(dy=q-b,x=cascade_s(fr,cy(q+h)),absolute=q)
    if method in KITS:
        algo,index=KITS[method]
        y=z['stale' if method.startswith('stale') else 'leaky' if method=='leaky-SOLT' else 'cal']
        freq=rf.Frequency.from_f(f,unit='hz')
        net=lambda a:rf.Network(frequency=freq,s=a,z0=50)
        kwargs={}
        if algo!=SOLT:
            zero=net(np.zeros((len(f),1,1),complex));kwargs.update(switch_terms=(zero,zero))
        if algo in (SOLT,EightTerm):kwargs.update(isolation=net(y[2]))
        c=algo(measured=[net(y[j]) for j in index],ideals=[net(z['sol'][j]) for j in index],**kwargs)
        q=cy(c.apply_cal(net(w)).s)
        b=cy(c.apply_cal(net(bg)).s)
        return dict(dy=q-b,x=c.embed(net(cy(q+h))).s,absolute=q)
    rec=method.endswith('CSp')
    data=[]
    for i in range(len(w)):
        args=dict(loads=z['loads'],reciprocal=rec)
        if method.startswith('absolute'):
            res=calibrate('absolute',waves=z['absolute_w'][:,i],series_wave=z['v'][i],r=.65,**args)
        elif method=='shared-board-GLS':
            a,g=fit_chart(z['loads'],sym(z['bg'][:,i]),z['loads'])
            val=a.inverse(sym(w[i]))
            res=dict(delta_y=val-a.inverse(sym(bg[i])),held_waves=a.apply(val+h[i]),diagnostics={'train_pct':100*np.linalg.norm(a.apply(z['loads'])-z['bg'][:,i])/np.linalg.norm(z['bg'][:,i])})
        else:
            ww=z['bg'][:,i]
            if rec:ww=sym(ww)
            res=calibrate('shared',waves=ww,target=sym(w[i]) if rec else w[i],heldloads=h[i],**args)
        data.append(res)
    if method.startswith('absolute'):return dict(absolute=np.stack([o['y'] for o in data]))
    return dict(dy=np.stack([o['delta_y'] for o in data]),x=np.stack([o['held_waves'] for o in data]),
                train=np.array([o['diagnostics']['train_pct'] for o in data]))
def bench():
    rows=[];out=O/'kits'
    for key in [*MEASURED,'EM-line','EM-bent']:
        for condition in ['reciprocal','directional']+(['raw'] if key in LIBRE or key=='NIST' else []):
            z,t=acquire(key,condition)
            label=key+'_'+condition
            save(out/'input'/(label+'.npz'),**z)
            save(out/'truth'/(label+'.npz'),**t)
            answers={}
            for method in [*KITS,'CalPod-style','shared-board-GLS','shared-full','shared-CSp','absolute-full','absolute-CSp']:
                count=len(KITS[method][1])+2 if method in KITS else 5 if method=='CalPod-style' else 6
                row=dict(key=key,front=condition,method=method,bins=len(z['f']),states=count,time_nominal=count*(.005+.002*len(z['f'])),
                     offline=count-2 if method.startswith('stale') else 0,reconnect=int(method in KITS and not method.startswith('stale')),error='')
                start=tick()
                try:
                    with warnings.catch_warnings(record=True) as w:
                        pred=run_kit(method,z)
                    row.update(warnings=len(w),warning=str(w[0].message) if w else '')
                    if not all(np.isfinite(v).all() for v in pred.values()):raise ValueError('nonfinite')
                    answers.update({method+'_'+k:a for k,a in pred.items()})
                except Exception as e:
                    row['error']=repr(e);print(key,condition,method,repr(e));traceback.print_exc()
                elapsed=tick()-start;row.update(wall=elapsed[0],cpu=elapsed[1]);rows.append(row)
            save(out/'prediction'/(label+'.npz'),**answers)
            print(label,len(answers),flush=True)
    dump(out/'sealed.json',rows);score()
def score():
    out=O/'kits'; rows=json.loads((out/'sealed.json').read_text())
    for r in rows:
        tag=r['key']+'_'+r['front']+'.npz'
        with np.load(out/'truth'/tag) as t,np.load(out/'prediction'/tag) as a:
            prefix=r['method']+'_'
            for name,truth in [('dy',t['q']-t['base']),('x',t['held']),('absolute',t['q'])]:
                if prefix+name in a:
                    err=100*rel(a[prefix+name],truth)
                    r[name]=np.median(err);r[name+'_max']=np.max(err)
                    if name=='absolute':r['S_abs_max']=norm(cy(a[prefix+name])-t['target']).max()
            if prefix+'train' in a:r['train']=np.median(a[prefix+'train'])
    wcsv('classical.csv',rows)
if __name__=='__main__':bench()
