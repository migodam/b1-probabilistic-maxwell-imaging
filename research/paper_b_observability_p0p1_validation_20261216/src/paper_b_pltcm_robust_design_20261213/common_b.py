"""Shared Paper B contract. No tagged target data enter design."""
import os,sys,json,math,time,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
P=HERE.parent/'tap_tcm_hardware_codesign_flagship_20261213'
OUT=Path(os.getenv('PB_OUT',HERE/'data')).resolve()
OUT.mkdir(parents=True,exist_ok=True)
SCR=Path(os.getenv('PB_SCR',HERE.parents[1]/'.artifacts'/HERE.name/'compute')).resolve()
SCR.mkdir(exist_ok=True,parents=True)
os.environ['P6_SCR']=str(SCR)
sys.path.insert(0,str(P))
import design as d, hardware as h, model, invert as v
from design import np, la
from scipy.spatial import ConvexHull
from scipy.fft import dct
from functools import lru_cache
from copy import deepcopy
def read(p):return json.loads(Path(p).read_text())
def csvread(p):
    with open(p) as f:return list(csv.DictReader(f))
def safe(p,**kw):
    t=p.with_suffix('.%d.npz'%os.getpid());np.savez_compressed(t,**kw);t.replace(p)
G0=read(d.DATA/'geometry.json')
target={float(f):np.asarray(r['point']) for f,r in read(d.DATA/'frozen_layout.json')['targets'].items()}
def gs():
    return read(OUT/'candidates.json')
def geom(name):
    if name=='B031':return read(d.DATA/'auxiliary.json')[name]
    return gs()[name]
def getplan(name):
    if name=='B031':return read(OUT/'literal'/'plan.json')
    return read(OUT/'high'/name/'plan.json')
def sample():
    rng=np.random.default_rng(13121501)
    out=dict(S1=G0['S1'],S2=G0['S2'],Flat=dict(G0['S2'],roof=0.))
    for fam,n in zip('RGML',[40,32,32,24]):
        a=0
        while a<n:
            u=rng.uniform
            if fam=='R':
                g=d.array_geo(z=u(-.04,.04,4),bz=u(-.04,.04,8),tilt=u(-14,14,4),bt=u(-14,14,8))
            elif fam=='G':
                m=rng.choice(8,rng.integers(1,5),replace=False)
                b=np.full(8,.238);br=np.full(8,.118);bt=u(-7,7,8)
                b[m]=u(.151,.198,len(m));br[m]=u(.055,.12,len(m));bt[m]=u(-38,38,len(m))
                g=d.array_geo(r=u(.22,.24,4),tilt=u(-11,11,4),z=u(-.035,.035,4),b=b,br=br,bz=u(-.04,.04,8),bt=bt)
                g['roof']=float(rng.choice([0,-.009,-.012]))
            else:
                g=deepcopy(G0['S2'])
                for k,span in [('z',.025),('bz',.04),('bt',np.where(np.array(g['b'])<.21,35,8)),('tilt',12)]:
                    x=np.array(g[k])
                    g[k]=(u(-1,1,len(x))*span if fam=='M' else x+u(-1,1,len(x))*.21*span).tolist()
                if fam=='L':
                    for k in ('b','r','br'):g[k]=(np.array(g[k])+u(-.003,.003,len(g[k]))).tolist()
                g['roof']=float(rng.choice([0,-.009,-.012]))
            if d.clearance(g)<.009:continue
            a+=1;out[fam+('%03d'%a)]=g
    return out
@lru_cache(None)
def basis(n):
    c=dct(np.eye(n),norm='ortho',axis=0)[:3].T
    return np.kron(c,np.kron(c,c))
def first_margin(p,f):
    # Positive iff old power target lies strictly inside unbounded-dwell hull
    y=p/target[f]-1
    return -ConvexHull(y).equations[:,-1].max()
def metric(A,H,n):
    gram=A.T@A;scale=.01*n**3
    lam,V=la.eigh(gram);s=np.maximum(0,lam)**.5;keep=s**2*scale>=1
    sv=s*np.sqrt(scale)
    odd=A.reshape(len(A),-1,n)
    odd=((odd[:,:,:n//2]-odd[:,:,::-1][:,:,:n//2])/np.sqrt(2)).reshape(len(A),-1)
    ro=int(np.sum(la.eigvalsh(odd.T@odd)*scale>=1))
    phi=np.log1p(s*s*scale).sum()
    small=A@basis(n);E=la.svdvals(small)[-1]*np.sqrt(scale)
    result=dict(rank=int(keep.sum()),odd=ro,D=phi,E=E,Efull=sv[0],s48=sv[-48],s60=sv[-60])
    for k,b in [('3',H[1]),('4',np.vstack(H))]:
        hV=b@V
        t=la.norm(hV[:,keep]/s[keep])
        risk=la.norm(hV/np.sqrt(s*s+4))/la.norm(b)
        score=phi+4*ro-45*np.log1p(t)-25*np.log(risk)
        result.update({'T'+k:t,'risk'+k:risk,'PL'+k:score})
    return result
def block(a,f,cfg,x):
    z,ec,err=v.wave(a,x)
    s,i=h.block(z,cfg)
    J=d.jac(ec,i,a[-1])*np.repeat(np.sqrt(cfg[2]),10)[:,None]/h.SIG
    ih=(2*np.sqrt(50)*np.linalg.inv(z+np.eye(12)*(50+h.tune(f))))[None,:,d.hidden]
    H=d.real(d.jac(ec,ih,a[-1]))/h.SIG
    return d.real(J),H,z,err
def basecfg(f):return (*h.states(f,d.CODES),np.ones(20),1.)
def config(plan,f):
    cf=plan[str(f)]
    return (*h.states(f,cf['codes']),np.array(cf['weights']),1.)
def assembled(arm,f,n=8,level='main'):
    return model.model(arm,f,n,level,geom(arm))
