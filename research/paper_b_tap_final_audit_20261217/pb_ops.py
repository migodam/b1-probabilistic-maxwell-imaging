"""Port reactions and audit I/O. No legacy Python modules are imported.
The circuit functions loads..act reproduce Inv_SLAM's abc_mechanism_audit_20261216/b_model.py.
"""
from pathlib import Path
from functools import lru_cache
from itertools import product
import csv,json,sys,os,time,resource
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import scipy.linalg as la
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=Path(os.environ.get('AUDIT_OUT',REPO/'.artifacts'/HERE.name)).resolve()
DATA=HERE/'data'
OLD=HERE.parent/'paper_b_observability_p0p1_validation_20261216'
ABS=HERE.parent/'paper_b_absolute_spectrum_20261216'
ABC=HERE.parent/'abc_mechanism_audit_20261216'
ARC=REPO/'.artifacts'/ABS.name
SRC=OLD/'src'/'tap_tcm_hardware_codesign_flagship_20261213'
for d in [DATA,OUT,OUT/'ranks',OUT/'bounds']:d.mkdir(exist_ok=True,parents=True)
ACTIVE=np.array([1,4,7,10])
HIDDEN=np.setdiff1d(np.arange(12),ACTIVE)
S,T=np.triu_indices(12)
A,B=np.triu_indices(4)
OFF=S!=T
CODES=np.indices((3,)*8,dtype=np.int8).reshape(8,-1).T.copy()
TONES=(2700,3000,3150,3500)
TAUS=(.5,.75,1.,1.5,2.,3.,5.)
MODES=('known','removed','soft')
LABEL=('S1','S2')
P7NAME="Shared_RWG_A6_A7_P7"
AMP=.1*np.sqrt(512.)
SIG=4e-4
FLOOR=.035
def asreal(z):return np.vstack((z.real,z.imag))
def relative(a,b):return float(la.norm(a-b)/max(la.norm(b),1e-30))
def code(c):return ''.join(str(i) for i in c)
def csvrows(f):
    with open(f,newline='') as p:return list(csv.DictReader(p))
def write(file,rows):
    rows=list(rows)
    assert rows,file
    with (DATA/file).open('w',newline='') as o:
        writer=csv.DictWriter(o,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def stat():return time.perf_counter(),time.process_time()
def cost(t):
    return dict(wall_s=time.perf_counter()-t[0],cpu_s=time.process_time()-t[1],
                peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024))
def load(p):
    with np.load(p,allow_pickle=False) as y:return {k:y[k] for k in y.files}
def save(p,**kw):
    tmp=p.with_suffix('.work.npz')
    np.savez_compressed(tmp,**kw)
    tmp.replace(p)
def name(tag):
    if tag=='P7':return P7NAME
    if tag in ('F18','F22'):return tag+'_balanced'
    return 'locked_plan'
@lru_cache(None)
def targets():
    p=json.loads((SRC/'data/frozen_layout.json').read_text())
    return {f:np.array(p['targets'][str(f/1000)]['point']) for f in TONES}
@lru_cache(12)
def field(tag,n,f):
    if tag in ('RWG','P7'):
        y=load(ARC/'em'/f'{tag}_{n}_{f}.npz')
        if tag=='RWG':
            for bg,k in [('empty','dg'),('sphere','dg8')]:
                y[k]=load(ARC/'fem/dg'/f'{n}_RWG_{f}_{bg}.npz')['dg']
    elif tag=='F3':
        a,b=[load(ARC/'fem'/f'{n}_F3_{f}_{bg}.npz') for bg in ('empty','sphere')]
        y={'z':a['z'],'dz':a['dz'],'z8':b['z'],'dz8':b['dz']}
    else:y=load(OUT/'fields'/f'{tag}_{n}_{f}.npz')
    for k in ('z','z8','z16','dz','dz8','dg','dg8'):
        if k in y:assert np.isfinite(y[k]).all() and relative(y[k],y[k].swapaxes(-1,-2))<2e-8,(tag,n,f,k)
    assert y['dz8'].shape==(512,12,12)
    return y
def valid(c,w):
    assert c.shape==(20,8) and ((0<=c)&(c<=2)).all() and (c==np.rint(c)).all()
    assert len(np.unique(c,axis=0))==20 and w.min()>=FLOOR-2e-10 and abs(w.sum()-20)<2e-9
    return c.astype(int),w
@lru_cache(None)
def schedule(s,n,f):
    if s=='locked_plan':
        r=json.loads((OLD/'locked/designs.json').read_text())[n]['plan'][str(f/1000)]
        assert not np.any(r['route'])
        c,w=np.array(r['codes']),np.array(r['weights'])
    elif s==P7NAME:
        rs=[r for r in csvrows(ABS/'data/schedule.csv') if r['plan']==s and r['layout']==n and round(float(r['GHz'])*1000)==f]
        c=np.array([list(map(int,r['code'])) for r in rs]);w=np.array([float(r['dwell']) for r in rs])
    else:
        h=json.loads((OUT/(s+'.json')).read_text())[str(f)][n]
        return valid(CODES[h['idx']],np.array(h['weights']))
    rr=[r for r in csvrows(ABC/'data/B_schedule.csv') if r['plan']==s and r['solver']==('P7' if s==P7NAME else 'RWG') and r['layout']==n and int(r['MHz'])==f]
    assert len(rr)==20
    assert [code(x) for x in c]==[r['code'] for r in rr]
    assert np.abs(w-np.array([float(r['dwell']) for r in rr])).max()<1e-13
    return valid(c,w)
def loads(f,c):
    ghz=f/1000.
    x=2*np.pi*ghz*np.array([4.7,8.2,10.])/(1.-(ghz/np.array([12.7,8.3,7.4]))**2)
    components=1.5+x/50+1j*x
    index=2 if f<=3010 else (1 if f<3400 else 0)
    bank=np.full((len(c),12),index)
    bank[:,HIDDEN]=c
    z=components[bank]
    z[:,ACTIVE]+=50
    return z,bank,components

def port(z,ld):
    j=(2*np.sqrt(50.))*np.linalg.solve(z[None]+np.eye(12)*ld[:,:,None],np.eye(12)[:,ACTIVE][None])
    return np.eye(4)-np.sqrt(50.)*j[:,ACTIVE],j

def powers(y,f,c):
    ld,bank,branches=loads(f,c)
    nul=np.full(12,50+1j*ld[0,ACTIVE[0]].imag)
    nul[ACTIVE]=ld[0,ACTIVE]
    b=-100*la.inv(y['z']+np.diag(nul))[np.ix_(ACTIVE,HIDDEN)]
    r=branches[c]-1j*nul[0].imag
    first=(b[None]*((r-50)/(r+50))[:,None,:])@b.T
    shift=port(y['z16'],ld)[0]-port(y['z'],ld)[0]
    return np.column_stack([np.mean(abs(first)**2,axis=(1,2)),np.mean(abs(shift[:,A,B])**2,axis=1)])

def W(y,bg):
    return .5*AMP/SIG*y['dz8' if bg=='sphere' else 'dz'][:,S,T].T
def bilinear(j):
    # Upper triangle of I^T dZ I. Both transposes here are unconjugated.
    x=np.swapaxes(j[:,:,A],1,2)
    y=np.swapaxes(j[:,:,B],1,2)
    m=x[:,:,S]*y[:,:,T]
    m[:,:,OFF]+=x[:,:,T[OFF]]*y[:,:,S[OFF]]
    return m
def act(y,f,c,bg):
    ld,bank,branches=loads(f,c)
    s0,j0=port(y['z'],ld)
    m0=bilinear(j0)
    if bg=='empty':return m0
    s,j=port(y['z8'],ld)
    m=bilinear(j)
    geom=.5*(m@y['dg8'][:,S,T].T-m0@y['dg'][:,S,T].T)
    du=.5*(j[:,:,A]*j[:,:,B]-j0[:,:,A]*j0[:,:,B]).swapaxes(1,2)
    esr=du*.1*branches.real[bank][:,None,:]
    # One electrical degree. Active branches use the reference-plane term instead.
    dl=1j*np.pi/180*(ld**2-2500)/100
    dl[:,ACTIVE]=0
    pair=np.eye(12)[ACTIVE[A]]+np.eye(12)[ACTIVE[B]]
    ph=du*dl[:,None]+1j*np.pi/180*(s-s0)[:,A,B,None]*pair[None]
    el=(np.stack([esr,ph],axis=-1)[:,:,:,None,:]*np.eye(3)[bank][:,None,:,:,None]).reshape(len(c),10,72)
    return np.concatenate([m,geom/SIG,el/SIG],axis=2)


def odd(J):
    z=J.reshape(len(J),-1,8)
    return ((z[:,:,:4]-z[:,:,7:3:-1])/np.sqrt(2)).reshape(len(J),-1)
def stack(tag,n,sche,who=None,cplx=False):
    seq=[[],[],[]];diffs=[]
    for f in TONES:
        c,w=schedule(sche,who or n,f)
        y=field(tag,n,f)
        root=np.repeat(np.sqrt(w),10)[:,None]
        for i,bg in enumerate(('empty','sphere')):
            M=act(y,f,c,bg).reshape(200,-1)
            J=(M[:,:78]@W(y,bg))*root
            seq[i].append(J)
            if i:seq[2].append(M[:,78:]*root)
            ld=loads(f,c)[0]
            cur=port(y['z8' if i else 'z'],ld)[1]
            # Test complex-symmetric packed contraction against direct production.
            pick=np.array([0,77,252,345,511])
            z=y['dz8' if i else 'dz'][pick]
            direct=.5*AMP/SIG*((cur[:,None].transpose(0,1,3,2)@z[None]@cur[:,None])[:,:,A,B]).transpose(0,2,1).reshape(200,-1)*root
            diffs.append(relative(J[:,pick],direct))
    e,j,b=map(np.vstack,seq)
    assert max(diffs)<1e-10 and b.shape==(800,120)
    if cplx:j=np.hstack((j,-1j*j))
    return asreal(e),asreal(j),asreal(b),max(diffs)
def sv(path,tag,n,plan,who=None,cplx=False):
    if path.exists():return
    t0=stat()
    E,J,G,check=stack(tag,n,plan,who,cplx)
    assert J.shape==(1600,1024 if cplx else 512)
    u,s,v=la.svd(G,full_matrices=False)
    r=int(np.sum(s>1e-6*s[0]))
    chosen=len(s) if n=='S2' else r
    assert n!='S2' or chosen==r
    Q=la.qr(G,mode='economic',pivoting=True)[0][:,:chosen]
    Jproj=J-u[:,:chosen]@(u[:,:chosen].T@J)
    qr=relative(Jproj,J-Q@(Q.T@J))
    out=dict(A=J,B=G,empty=la.svdvals(E),empty_odd=la.svdvals(odd(E)),bs=s)
    for m,y in zip(MODES,(J,Jproj,J-(u*(1.-np.sqrt(3/(3+s*s))))@(u.T@J))):
        out[m+'_odd']=la.svdvals(odd(y))
        if cplx:
            U,h,V=la.svd(y,full_matrices=False)
            out[m+'_energy']=np.sum(V[:,:512]**2,axis=1)
            out[m+'_V']=V
        else:h=la.svdvals(y)
        out[m]=h
    meta=dict(case=tag,layout=n,schedule=plan,source=who or n,parameters=J.shape[1],B_rank=r,
              Bmin=s[-1]/s[0],removed=chosen,qr_rel=qr,direct_rel=check,**cost(t0))
    save(path,**out,meta=json.dumps(meta))
    print('spectrum',tag,n,plan,J.shape[1],r,round(meta['wall_s'],2),int((out['removed']>=1).sum()),flush=True)
def rankpath(case,n):return OUT/'ranks'/f'{case}_{n}.npz'
def definition(case):
    return {'C0':('RWG',True),'C03':('LOSS',True)}.get(case,(case,False))
def spectra(case):
    tag,cplx=definition(case)
    for n in LABEL:sv(rankpath(case,n),tag,n,name(tag),cplx=cplx)
def summary(h,tau):
    count=int((h>=tau).sum())
    return count,(h[count-1] if count else 0.),(h[count] if count<len(h) else np.nan)

