"""OFFLINE synthetic acquisition only. New entropy is opt-in, replay uses the archived seed."""
from cavity import *
import secrets
from scipy.spatial.transform import Rotation
names=['eccentric core shell','twin void','cut torus','twisted pair','ribbed tube',
       'dimpled prism','split saddle','triple inclusion']
def shape(label,rng):
    axis=(np.arange(36)-17.5)/18.
    p=np.stack(np.meshgrid(axis,axis,axis,indexing='ij'),-1)
    q=(p-rng.uniform(-.06,.06,3))@Rotation.random(random_state=rng).as_matrix()
    x,y,z=np.moveaxis(q/rng.uniform(.94,1.04,3),-1,0)
    a=rng.uniform(8.5,12.5);b=rng.uniform(4.2,6.2)
    r=np.hypot(x,y);phi=np.arctan2(y,x)
    if label==0:
        o=(x/.89)**2+(y/.72)**2+(z/.66)**2<=1
        h=((x-.16)/.55)**2+((y+.07)/.47)**2+(z/.45)**2<=1
        c=(x-.26)**2+(y+.14)**2+(z-.075)**2<.29**2
        w=b*o*~h+a*c
    elif label==1:
        o=(x/.85)**4+(y/.68)**4+(z/.6)**4<1
        v=((abs(x)-.362)/.261)**2+((y-.20*x)/.37)**2+(z/.39)**2<1
        w=a*o*~v
    elif label==2:
        w=a*(((r-.576)/.287)**2+((z-.16*np.sin(2*phi))/.341)**2<=1)*~((x>.25)&(abs(y)<.17))
        w=np.maximum(w,b*((x+.10)**2+y**2+(z+.10)**2<.21**2))
    elif label==3:
        u=x*np.cos(2.1*z)+y*np.sin(2.1*z);v=-x*np.sin(2.1*z)+y*np.cos(2.1*z)
        w=np.where(u>0,a,b)*((abs(u)-.37)**2+(1.24*v)**2<.326**2)*(abs(z)<.705)
    elif label==4:
        out=.63+.11*np.cos(4*phi+1.2*z)
        w=a*(r<out)*(r>.30)*(abs(z-.13*np.sin(3*phi))<.535)
        w=np.maximum(w,b*(r<.31)*(abs(x)<.1)*(abs(z)<.51))
    elif label==5:
        w=a*(abs(x)<.65)*(abs(y+.14*z)<.58)*(abs(z-.15*x)<.55)*(x+y<.94)
        w*=(x**2+(y-.33)**2+(z-.38)**2>.43**2)&((x+.31)**2+(y+.42)**2+(z+.39)**2>.325**2)
    elif label==6:
        w=a*(r<.84)*(abs(z-.7*(x*x-y*y))<.236)*(abs(x-.12*np.sin(6*y))>.092)
        w=np.maximum(w,b*((x/.64)**2+(y/.22)**2+((z+.4)/.235)**2<1))
    else:
        w=np.zeros_like(r)
        for l in range(3):
            t=2*np.pi*l/3
            o=((x-.46*np.cos(t))/.33)**2+((y-.46*np.sin(t))/.337)**2+((z+.15*(1-l))/.498)**2<1
            w=np.maximum(w,o*(a if l!=1 else b))
    return w.reshape(12,3,12,3,12,3).mean((1,3,5))
def generate():
    vault=B/'vault';vault.mkdir(exist_ok=True,parents=True)
    seed=vault/'seed.txt'
    if not seed.exists():
        assert '--new' in sys.argv
        seed.write_text(str(secrets.randbits(120)))
    rng=np.random.default_rng(int(seed.read_text()))
    g=codes();objs={};raw={};rows0=[]
    for obj,label in zip(ids,rng.permutation(len(ids))):
        phase=np.zeros((5,14))
        phase[:,B0]=np.deg2rad((rng.uniform(-.8,.8,8)+rng.uniform(-.3,.3,(5,8)))*np.array([1.6,1.6,1.,1.,1.6])[:,None])
        pol=np.ones((4,12));pool=rng.permutation(B0);start=0
        for k in range(4):
            start+=rng.integers(0,3);cnt=int(rng.integers(2,7))
            pol[k,np.roll(pool,start)[:cnt]]=-1.
        objs[obj]=dict(name=names[label],x=shape(label,rng),phase=phase,pol=pol)
        raw[obj]=[]
    blank=[]
    for l,f in enumerate(freq):
        mod=make(f,12)
        blank.append(field(mod,np.zeros(12**3))[0][:12,:12])
        for obj,data in objs.items():
            s=field(mod,data['x'],audit=True)[0]
            s=flip(s,np.exp(1j*data['phase'][l]))
            raw[obj].append(s)
            a=mod.last_audit
            rows0.append(dict(obj=obj,f=f,rho=norm(s,2),**a))
            assert norm(s,2)<1 and a['relative_state_residual']<1.e-9
        del mod
        print('generated frequency',l,flush=True)
    save(B/'legal/design.npz',blank=np.array(blank[:4]),g=g[:4],active=A0,f=freq[:4],groups=groups())
    for obj,data in objs.items():
        s=np.array(raw[obj])
        w=np.array([waves(u[:12,:12],A0,v) for u,v in zip(s,g)])
        h=np.array([held(u,v) for u,v in zip(s[:4],g[:4])])
        ew=design.wave_noise(rng,5*24,4).reshape(w.shape)
        ex=design.wave_noise(rng,4*15,4).reshape(4,15,4,4)
        eh=design.noise(rng,h.shape)
        sale=dict(s=s,w=w,h=h,g=g,blank=blank,**data)
        for db in dbs:
            sig=design.time_budget(4,24,db)['thermal_sigma']
            y=w+sig*ew
            # At the propagation-plane solver, the Maxwell model has a known nominal reference.
            save(B/'legal'/f'{obj}_{db}.npz',y=y[:4],sig=sig,stale=flip(np.array(blank[:4]),data['pol']))
            save(B/'cross'/f'{obj}_{db}.npz',xobs=cross(s[:4,:12,:12])+sig*ex)
            sale[f'h1_{db}']=h+sig*eh
            sale[f'h2_{db}']=y[4]
        save(vault/f'{obj}.npz',**sale)
    write(vault/'states.csv',rows0)
    write_json(B/'ready.json',ids)
if __name__=='__main__':generate()
