"""Two budgets and common physical priors for networks and measured cavity repeats."""
from base import *
from intrinsic import fit,waves,canonical,frame,basis
from network import z_to_s
from itertools import product
import stages as v8,zipfile,io
store=O/'edge'
raw=store/'raw'
follow=False
methods=['free','cayley','add','etr','lm','rtr']
def modal():
    for i in range(12):
        rng=np.random.default_rng(3124000+i)
        U=np.linalg.qr(rng.normal(size=(8,8)))[0]
        aux=rng.uniform(.32,.84,7)*np.exp(2j*np.pi*rng.random(7))
        other=aux*np.exp(1j*rng.uniform(-.15,.15,7))
        # δ=2Q(f-f0)/f0. A real displacement of the resonance moves the unit phasor.
        x=.12+.34*rng.random()
        phase=(1+1j*x)/(1-1j*x)
        a=np.array([0,2,4,6])
        g=.89*np.exp(2j*np.pi*rng.integers(0,3,(24,4))/3)
        eps=mirror(noise(rng,4,24))
        for r,db in product([.70,.90,.98,.995],[45,80]):
            target=U@np.diag(np.r_[-r,r*aux])@U.T
            start=U@np.diag(np.r_[-r*phase,r*other])@U.T
            sd=10**(-db/20)/np.sqrt(2)
            w=waves(target,a,g);y=w+sd*eps
            for angle in [0,90,180]:
                h=np.exp(1j*np.deg2rad(angle))
                dat=dict(s0=h*start,a=a,g=g[:16]/h,y=h*y[:16],sigma=sd)
                test=dict(s=h*target,g=g[16:]/h,w=h*w[16:],yn=h*y[16:],q=3000.,detune=x)
                yield dict(family='modal',obj=i,r=r,db=db,phase=angle),dat,test

def closed():
    path=Q1/'closed_modal'
    c=json.loads((path/'contract.json').read_text())
    a=np.array([1,4,7,8])
    with np.load(path/'legal.npz') as x,np.load(path/'sealed.npz') as z:
        b=sym(z_to_s(x['z_empty_fine'])[0])
        for db in [70,80]:
            k=f'p4_k20_s{db}_r2_l1'
            sd=c['conditions'][k]['thermal_sigma']
            for i in range(6):
                dat=dict(s0=b,a=a,g=x[k+'_gamma'][:16],y=x[k+'_raw'][i,:16],sigma=sd)
                test=dict(s=z['s_train_clean'][i],g=x[k+'_gamma'][16:],
                    w=z[k+'_wave_clean'][i,16:],yn=x[k+'_raw'][i,16:])
                yield dict(family='closed',obj=i+1,r=0,db=db,phase=0),dat,test

def measured():
    with zipfile.ZipFile(raw/'repeatability.zip') as z:
        for n,folder in enumerate(sorted(t for t in z.namelist() if t.endswith('/'))):
            bank=[];idx=np.array([0,2500,5000,7500,10000])
            for name in sorted(t for t in z.namelist() if t.startswith(folder) and t.endswith('s2p')):
                f=z.read(name).splitlines()
                assert b'Hz S  dB' in f[7]
                dat=np.loadtxt(io.BytesIO(b'\n'.join(f[8+i] for i in idx)))
                assert np.allclose(dat[:,0],np.linspace(3.9e9,4e9,5))
                # Touchstone order S11,S21,S12,S22. Store only S21 as the upper reciprocal input.
                s=(10**(dat[:,1::2]/20)*np.exp(-1j*np.deg2rad(dat[:,2::2]))).reshape(-1,2,2)
                bank.append(s)
            assert len(bank)==10
            for j in range(5):
                arr=np.array(bank)[:,j]
                obs=mirror(arr[:5])
                dat=dict(s0=.25*np.eye(2,dtype=complex),a=np.arange(2),g=np.empty((5,0)),y=obs,
                    sigma=max(1e-8,rms(packed(obs-obs.mean(0)))/np.sqrt(2)),reg=0.)
                test=dict(s=sym(arr[5:].mean(0)),w=arr[5:,1,0],yn=arr[5:,1,0],g=np.empty((5,0)),
                          orient=arr[5:,0,1],freq=dat_freq(j))
                yield dict(family='nist',obj=folder[:-1],r=0,db=0,phase=j),dat,test
def dat_freq(j):return 3.90+.025*j
def key(row):return '_'.join(str(row[k]) for k in ('family','obj','r','db','phase'))
def generate():
    rows=[]
    for generator in [modal,closed,measured]:
        for ident,dat,test in generator():
            name=key(ident)
            save(store/'legal'/(name+'.npz'),**dat)
            save(store/'vault'/(name+'.npz'),**test)
            rows.append(dict(**ident,id=name))
    write(store/'cases.csv',rows)
    print('edge input count',len(rows),flush=True)
def run():
    rows=read(store/'cases.csv')
    for i,row in enumerate(rows):
        path=store/('revpred' if follow else 'pred')/(row['id']+'.npz')
        if path.exists(): continue
        data=load(store/'legal'/path.name)
        out={}
        for cap in [12,80]:
            for m in np.roll(methods,i%len(methods)):
                s,h=fit(**data,method=m,cap=cap)
                out[f'{m}_{cap}']=s
                for k,v in h.items():out[f'{m}_{cap}_{k}']=v
        save(path,**out)
        if not i%20:print(i,row['id'],flush=True)
    write_json(store/('revseal.json' if follow else 'seal.json'),[r['id'] for r in rows])
def score():
    rows=read(store/'cases.csv')
    assert [r['id'] for r in rows]==json.loads((store/('revseal.json' if follow else 'seal.json')).read_text())
    out=[]
    for row in rows:
        name=row['id']+'.npz'
        d,t,z=[load(store/v/name) for v in ('legal','vault','revpred' if follow else 'pred')]
        s=sym(t['s']); a=d['a'];r=norm(s,2)
        coord=v8._Coordinates(len(s),True)
        if r<1:
            _,inv,fac=coord.matrix(coord.initial(s))
            deriv=v8._ridge_jacobian(coord,inv,fac)
            kc=np.linalg.cond(deriv);kb=np.linalg.cond(basis(frame(s)))
        else:kc=kb=np.nan
        for m,cap in product(methods,[12,80]):
            nm=f'{m}_{cap}'; u=z[nm]
            sol,sign=canonical(u,s,a)
            v=norm(u,2)
            w=waves(u,a,t['g'])
            if row['family']=='nist':w=w[:,0,1]
            h=packed(waves(u,a,d['g'])-d['y'])
            out.append(dict(**row,method=m,cap=cap,true_norm=r,kc=kc,kb=kb,
                pole_gain=2/np.linalg.svd(np.eye(len(s))+s,compute_uv=False)[-1]**2,
                raw=rel(u,s),orb=rel(sol,s),change=mask(sign),fit_norm=v,
                passive=int(v<1),boundary=abs(v-r),defect=abs(v-r)/max(1-r,1.e-15),
                train_sigma=rms(h)/d['sigma']/np.sqrt(2),held=rel(w,t['w']),held_noisy=rel(w,t['yn']),
                qr=int(z.get(nm+'_fallback',0)),**{k[len(nm)+1:]:z[k].item() for k in z if k.startswith(nm+'_')}))
    write(E/('edge2.csv' if follow else 'edge.csv'),out)
    print('scored',len(out))
if __name__=='__main__':
    follow='revision' in sys.argv
    folder=store
    if follow:
        methods=['scale','chord','both','project']
    for task in sys.argv[1:]:
        if task!='revision':globals()[task]()
