"""C1. Four graph stabilizers, reciprocal exceptional standard and paired physical readouts."""
from rfcore import *
def kernel(y,n,sp):
    bs=tangent(n) if sp else np.eye((2*n)**2).reshape(-1,2*n,2*n)
    a,b,c,d=blocks(bs[:,None]);A=(a@y+b-y@(c@y+d)).reshape(len(bs),-1).T
    s=np.linalg.svd(A,compute_uv=False)
    nz=s[s>1e-10*s[0]]
    return len(bs)-len(nz),nz[-1]/s[0]
def jordan(n):
    H=np.fliplr(np.eye(n));U=(np.eye(n)+H)/2+1j*(np.eye(n)-H)/2
    K=U@np.eye(n,k=1)@U.conj().T
    assert np.linalg.norm(K-K.T)<1e-12
    return .95*np.eye(n)+.47*K
def geometry():
    rng=np.random.default_rng(6145)
    rows=[];twins=[]
    for n in (1,2,3,4,8):
        I=np.eye(n);y=standards(n)
        def draw():
            G=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
            return I+.65*sym(G)/np.linalg.norm(G)
        g=np.stack([draw() for _ in range(5)])
        f=np.concatenate([y[:3],jordan(n)[None]])
        bad=y.copy()
        if n>1:bad[-1,:1,1:]=0;bad[-1,1:,:1]=0
        for label,Y in [('scalar3',y[:3]),('label4',y[:4]),('generic4',g[:4]),('generic5',g),('broken5',bad),('ring5',y),('Jordan4',f),('repeated4',y[[0,1,2,2]])]:
            gl,gap=kernel(Y,n,False);sp,sg=kernel(Y,n,True)
            rows.append(dict(n=n,design=label,linear_nullity=gl,sp_lie_nullity=sp,linear_gap=gap,sp_gap=sg))
            if n>=2 and label in ['label4','generic4','Jordan4','ring5']:
                assert (gl,sp)==({'label4':(n,0),'generic4':(n,0),'Jordan4':(n,0),'ring5':(1,0)}[label])
        if n==1:continue
        B=draw();M=block(-I,I-B,I,I+B);D0=I.copy();D0[0,0]=-1
        D1=I.copy();D1[0,0]=1.07
        U=draw()
        for label,A in [('sign',D0),('scale',D1)]:
            H=block(A,0*I,0*I,A);Ap=M@H
            twins.append(dict(n=n,kind=label,agree4=norm(wave(M,y[:4])-wave(Ap,y[:4])).max(),fifth=norm(wave(M,y[-1])-wave(Ap,y[-1])),check=norm(wave(M,U)-wave(Ap,U))))
    write('rank.csv',rows);write('twins.csv',twins)
    off=[]
    for u in [.8,.95,.99,.999,1.,1.001,1.01,1.05,1.2]:
        L=.95*np.eye(2)+.47*np.array([[1j*u,-1],[-1,-1j/u]])
        A=L-np.eye(2)*np.trace(L)/2
        sep=.47*abs(u-1/u)
        row=dict(f_over_f0=u,separation=sep,discrete_branches=1 if u==1 else 2)
        if u!=1:
            D0=A/(.5j*sep)
            row.update(alt_norm=np.linalg.norm(D0,2),orth_defect=norm(t(D0)@D0-np.eye(2)),comm=norm(L@D0-D0@L))
        off.append(row)
    write('detuning.csv',off)
def acquire(key):
    p=key+'_reciprocal.npz';x=unpack(O/'kits/input'/p);t0=unpack(O/'kits/truth'/p)
    F=t0['front'];q=t0['q'];base=t0['base']; y=x['loads']
    assert norm(y-standards(2)).max()<1e-12
    noise=x['bg'].swapaxes(0,1)-cascade(F[:,None],cy(base[:,None]+y))
    en=x['w']-cascade(F,t0['target'])
    # Preserve parent realizations for common states. Use label noise for the hybrid position.
    terms={}
    for mis in (0,.001,.01,.05):
        y4=J4.copy();y4[3,0,0]+=1j*.47*mis
        w=cascade(F[:,None],cy(base[:,None]+y4))
        terms[f'ratio{mis}']=w
    terms['five']=cascade(F[:,None],cy(base[:,None]+y))
    terms['target']=cascade(F,t0['target'])
    # State-locked and dynamic drifts apply to clean waves. Preserve original receiver noise.
    v=np.concatenate([cascade(F[:,None],cy(q[:,None]+y)),cascade(F,cy(series(q,.65)))[:,None]],1)
    e=np.concatenate([x['absolute_w'].swapaxes(0,1),x['v'][:,None]],1)-v
    hold=cascade(F,cy(series(q,.34)+x['hold']))
    save(D/'seeds'/(key+'.npz'),f=x['f'],hold=x['hold'],e5=noise,et=en,clean=v,e6=e,**terms)
    save(D/'truth'/(key+'.npz'),q=q,dy=q-base,test=t0['held'],hold=hold)
def run1():
    geometry();runs=[]
    for key in KEYS:
        raw=unpack(D/'seeds'/(key+'.npz'))
        for tag,m in [('five',0),('ratio0',0),('ratio0.001',.001),('ratio0.01',.01),('ratio0.05',.05)]:
            y=standards(2) if tag=='five' else J4
            for a in ([0.,1.,10.] if m==0 else [1.]):
                for equal in ([False,True] if tag=='ratio0' and a>0 else [False]):
                    s=a*(np.sqrt(5/6) if equal else 1)
                    w=raw[tag]+s*raw['e5'][:,:len(y)];z=raw['target']+s*raw['et']
                    ident=f'c1_{key}_{tag}_{a:g}_{int(equal)}'
                    save(D/'legal'/(ident+'.npz'),y=y,w=w,z=z,hold=raw['hold'])
                    start=tick()
                    M=chart(y,w);b=decode(M,sym(w[:,0]));u=decode(M,sym(z))
                    pred=u-b;held=wave(M,u+raw['hold']);r=norm(wave(M[:,None],y)-w)
                    wall,cpu=tick()-start
                    save(D/'pred'/(ident+'.npz'),pred=pred,held=held,M=M)
                    runs.append(dict(id=ident,key=key,design='ring' if tag=='five' else 'Jordan',mis=m,scale=a,
                             budget='equal_dwell' if equal else 'equal_per_read',reads=len(y)+1,wall=wall,cpu=cpu,train_rms=np.sqrt(np.mean(r*r))))
    (D/'c1_locked.json').write_text(json.dumps(runs))
    for a in runs:
        t0=unpack(D/'truth'/(a['key']+'.npz'));z=unpack(D/'pred'/(a['id']+'.npz'))
        a.update(scores(z['pred'],t0['dy'],z['held'],t0['test']))
    write('minimum.csv',runs)
if __name__=='__main__':
    import sys
    if '--acquire' in sys.argv:
        for key in KEYS:acquire(key)
    run1()
