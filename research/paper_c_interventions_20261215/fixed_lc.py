"""Exploratory C1 extension: fixed LC, exact passivity screen versus noisy ranking."""
from rfcore import *
I=np.eye(2);C0=block(-I,I,I,I)
def snorm(M):
    a,b,c,d=blocks(M@C0)
    h=inv(d)
    return np.linalg.norm(block(b@h,2*t(h),2*h,-h@c),2,axis=(-1,-2))
def lc(s):
    v=np.array([np.exp(1j*np.pi/4)*np.sqrt(s),-np.exp(-1j*np.pi/4)/np.sqrt(s)]).T
    x=v[:,:,None]@v[:,None,:]
    y=np.broadcast_to(J4,(len(s),4,2,2)).copy()
    y[:,3]=.95*I+.47*x
    return y,v
def fit_lc(s,w,g=.58):
    y,u=lc(s)
    v=u[:,::-1]*np.array([-1,1]);H=np.stack([u,v],axis=-1)
    delta=(1j*(s-1/s))[:,None,None]
    assert np.min(abs(delta))>1.e-8 # At the exact exceptional frequency use J4.
    y[:,1]=g*I;y[:,2]=2*g*I
    w=sym(w);w0=w[:,0]
    i1,i2=inv(w[:,1]-w0),inv(w[:,2]-w0);P=2*g*(i1-i2);T=sym(i1-P/g);G=-2*P
    b=w[:,3]-w0;R=sym(P@b@inv(I-T@b)@G)
    x=factor((R-.95*G)/.47)
    z=factor(delta*G-x[:,:,None]@x[:,None,:])
    def candidate(sign):
        F=np.stack([x,sign*z],-1)@inv(H)
        L=-2*t(inv(F));C=T@L
        return block(L+w0@C,w0@F,C,F)
    first,second=candidate(1),candidate(-1)
    chosen=np.where((snorm(first)<snorm(second))[:,None,None],first,second)
    M=chart(y,w,initial=chosen)
    D0=H@np.diag([1,-1])@inv(H)
    alt=M@block(D0,0*D0,0*D0,D0)
    flip=snorm(M)>snorm(alt)
    return np.where(flip[:,None,None],alt,M),np.where(flip[:,None,None],M,alt)
def acquire(key):
    t0=unpack(O/'kits'/'truth'/(key+'_reciprocal.npz'))
    z=unpack(D/'seeds'/(key+'.npz'));f=z['f']
    for label,f0 in [('fixed',1.1e9),('band',np.sqrt(f[0]*f[-1]))]:
        s=f/f0
        y,_=lc(s)
        w=cascade(t0['front'][:,None],cy(t0['base'][:,None]+y))
        for lev in [0,1]:
            name=f'lc_{key}_{label}_{lev}'
            save(D/'legal'/(name+'.npz'),f=f,s=s,w=w+lev*z['e5'][:,:4],t=z['target']+lev*z['et'],hold=z['hold'])
def run(fresh):
    rows=[]
    for key in KEYS:
        if fresh:acquire(key)
        for label,lev in [('fixed',0),('fixed',1),('band',0),('band',1)]:
            name=f'lc_{key}_{label}_{lev}'
            x=unpack(D/'legal'/(name+'.npz'))
            tic=tick();m,m2=fit_lc(x['s'],x['w'])
            a=decode(m,sym(x['t']))
            pred=a-decode(m,sym(x['w'][:,0]));held=wave(m,a+x['hold'])
            s1=snorm(m);s2=snorm(m2);wall,cpu=tick()-tic
            y,_=lc(x['s'])
            gap=norm(wave(m[:,None],y)-wave(m2[:,None],y)).max()
            save(D/'pred'/(name+'.npz'),M=m,other=m2,pred=pred,held=held,s1=s1,s2=s2)
            rows.append(dict(id=name,key=key,label=label,noise=lev,wall=wall,cpu=cpu,
                  count=len(s1),unique=int(np.sum((s1<=1)&(s2>1))),both=int(np.sum(s2<=1)),neither=int(np.sum(s1>1)),
                  max1=np.max(s1),min2=np.min(s2),wave_twin_diff=gap))
    (D/'lc_locked.json').write_text(json.dumps(rows))
    for r in rows:
        z=unpack(D/'pred'/(r['id']+'.npz'));truth=unpack(D/'truth'/(r['key']+'.npz'))
        r.update(scores(z['pred'],truth['dy'],z['held'],truth['test']))
    write('lc.csv',rows)
if __name__=='__main__':
    import sys
    run('--acquire' in sys.argv)
