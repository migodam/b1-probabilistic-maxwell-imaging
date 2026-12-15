"""Port coordinates follow P6. RMS insertion losses applied to both waves."""
import design as d
import numpy as np,json
FS=(2.7,3.,3.15,3.5)
TEST=3.6
SIG=.0004
K=20
I=np.eye(12)
U=np.triu_indices(4)
ACTIVE=np.array(d.active)
SIDE=np.array([0,5,8,9])
ROUTES=ACTIVE+((np.arange(16)[:,None]>>np.arange(4))&1)*(SIDE-ACTIVE)
OTHERS=np.array([[i for i in range(12) if i not in row] for row in ROUTES])
GAIN=10**(-.45/20)
CODES=np.indices((3,)*8,dtype=np.int8).reshape(8,-1).T
def gain(name):
    return GAIN if name.startswith('S3') else 1.
def components(f,Q=50):
    # 0402DC typical self-resonances. Equivalent series branch Q excludes the switch.
    L=np.array([4.7,8.2,10.]);srf=np.array([12.7,8.3,7.4])
    X=2*np.pi*f*L/(1-(f/srf)**2)
    return 1.5+X/Q+1j*X
def tune(f,Q=50):
    return components(f,Q)[2 if f<=3.01 else (1 if f<3.4 else 0)]
def states(f,codes,route=0,Q=50):
    codes=np.asarray(codes,dtype=int).reshape(-1,8)
    r=np.broadcast_to(np.asarray(route,dtype=int),len(codes))
    ix=ROUTES[r]
    l=np.full((len(codes),12),50+tune(f,Q),complex)
    l[np.arange(len(codes))[:,None],OTHERS[r]]=components(f,Q)[codes]
    return l,ix
def drive(z,l,ix):
    a=z[None]+l[:,:,None]*I
    i=2*np.sqrt(50)*np.linalg.solve(a,I[ix].transpose(0,2,1))
    return np.eye(4)-np.sqrt(50)*i[np.arange(len(i))[:,None],ix],i
def read(z,f,Q=50):
    return I-100*np.linalg.inv(z+(50+tune(f,Q))*I)
def first(z,f,codes,route=0,Q=50):
    # P6 first return referenced after a common lossless reactance shift. All ESR remains in the physical branches.
    r=np.broadcast_to(np.asarray(route,int),len(codes));ia=ROUTES[r];ib=OTHERS[r]
    diag=np.full((len(codes),12),50+1j*tune(f,Q).imag)
    diag[np.arange(len(ia))[:,None],ia]+=tune(f,Q).real
    b=-100*np.linalg.inv(z[None]+diag[:,:,None]*I)[np.arange(len(ia))[:,None,None],ia[:,:,None],ib[:,None,:]]
    t=components(f,Q)[codes]-1j*tune(f,Q).imag
    return (b*((t-50)/(t+50))[:,None])@b.transpose(0,2,1)
def plan(name,f):
    data=json.loads((d.DATA/'plans.json').read_text())[name][str(float(f))]
    return tuple(np.asarray(data[k]) for k in ('codes','route','weights'))
def config(name,f):
    c,r,w=plan(name,f)
    l,ix=states(f,c,r)
    return l,ix,w,gain(name)
def upper(s):
    return s[:,U[0],U[1]]
def block(z,cfg):
    if len(cfg)==6:
        import pin
        s,i=pin.solve(z,cfg)
        return upper(s),i
    l,ix,w,t=cfg
    s,i=drive(z,l,ix)
    return upper(s)*t**2,i*t
def powers(z,zb,f,codes,r=0,t=1):
    l,ix=states(f,codes,r)
    firstwave=first(z,f,codes,r)
    ds=upper(drive(zb,l,ix)[0]-drive(z,l,ix)[0])
    return t**4*np.stack([np.mean(abs(firstwave)**2,axis=(1,2)),np.mean(abs(ds)**2,axis=1)],axis=1)
