"""B3 finite secants. Reuse the fixed 1968-edge Pillar 2 electromagnetic kernel."""
import os,sys,json
from pathlib import Path
import numpy as np
import scipy.linalg as la
ROOT=Path(__file__).resolve().parent
P=ROOT.parents[1]/"tap_tcm_hardware_codesign_flagship_20261213"
sys.path.insert(0,str(P))
import design as d, hardware as h, fine
D=Path(os.environ.get("PAIR_OUT",ROOT/"data")).resolve()
A=Path(os.environ.get("PAIR_CACHE",ROOT.parents[2]/".artifacts"/ROOT.parent.name/"pairs")).resolve()
for t in (D,A): t.mkdir(exist_ok=True,parents=True)
N=8
DIM=64
CENTER=np.full(DIM,2.)
DELTA=.30
R=DELTA*np.sqrt(N**3)
ODD=(2*(np.indices((4,4,4))[2].ravel()>=2)-1)/np.sqrt(DIM)
def profiles():
    gs=json.loads((d.DATA/"geometry.json").read_text())
    gen=np.random.default_rng(6121303)
    for k in range(4096):
        z=gen.uniform(-.035,.035,12); tilt=gen.uniform(-18,18,12)
        aa,bb=list(d.active),list(d.hidden)
        rnd=d.array_geo(z=z[aa],bz=z[bb],tilt=tilt[aa],bt=tilt[bb])
        if d.clearance(rnd)>.009:break
    else:raise RuntimeError('no admissible random design')
    geom=dict(S1=gs['S1'],R=rnd,S2=gs['S2'])
    schedules=json.loads((d.DATA/'plans.json').read_text())
    mapping={'S1c':('S1','S2'),'R':('R','S2'),'S2':('S2','S2'),'S1':('S1','S1')}
    extra=ROOT/'inputs'/'matched.json'
    if extra.is_file():
        ex=json.loads(extra.read_text())
        geom['Rm']=ex['geom']
        schedules['Rm']=ex['plans']
        mapping['Rm']=('Rm','Rm')
    return dict(geom=geom,draw_index=k+1,clearance={a:d.clearance(g) for a,g in geom.items()},
                mapping=mapping,plans={i:schedules[i] for i in set(y for _,y in mapping.values())})
SPEC=profiles()
ARMS=tuple(SPEC['mapping'])
def plan(arm,f):
    t=SPEC["plans"][SPEC['mapping'][arm][1]][str(float(f))]
    c=np.array(t['codes'],int);w=np.array(t['weights']);route=np.array(t['route'])
    assert c.shape==(20,8) and abs(w.sum()-20)<1e-6 and min(w)>0 and (route==0).all()
    return c,route,w
def cfg(arm,f):
    c,r,w=plan(arm,f)
    l,ix=h.states(f,c,r)
    return l,ix,w,1.
def path(g,f,n):return A/f'{g}-{round(f*1000)}-{n}.npz'
def load(g,f,n):
    with np.load(path(g,f,n)) as m:
        assert SPEC["geom"][g]==json.loads(str(m["geom"]))
        return m['z'],m['e'],m['G'],complex(m['q'])
def extend(x,n):
    X=x.reshape((4,)*3)
    for i in range(3):X=X.repeat(n//8,axis=i)
    return X.ravel()
def mask(n):
    m=np.zeros((n,)*3,bool)
    sl=slice(n//4,3*n//4);m[sl,sl,sl]=True
    return np.flatnonzero(m.ravel())
def setup():
    d.dump(D/'hardware.json',SPEC)
    times=[];echo=[]
    for tag,g in SPEC['geom'].items():
        for f in h.FS:
            t=d.clock()
            ck=A/f'{tag}-{int(round(f*1000))}.json'
            if not (ck.is_file() and all(path(tag,f,n).is_file() for n in (8,16))):
                box=d.Box(g,f,'main')
                assert len(box.z)==1968
                sym=d.rel(box.z,box.z.T)
                if tag in ('S1','S2'):
                    parent='S1' if tag=='S1' else 'B010'
                    c=np.load(d.DATA/'calibration'/f'{parent}_main_{round(1000*f)}.npz')
                    zb=c['zb'];err=float(c['err'])
                    assert d.rel(c['z'],box.zp)<1.e-11
                else:zb,err=fine.one(box,d.ball(16).reshape((16,)*3))
                res=[]
                for arm,(metal,_) in SPEC['mapping'].items():
                    if metal!=tag:continue
                    codes,r,w=plan(arm,f)
                    p=w@h.powers(box.zp,zb,f,codes,r)/20
                    target=np.array(json.loads((d.DATA/'frozen_layout.json').read_text())['targets'][str(f)]['point'])
                    res.append(dict(arm=arm,GHz=f,first_dB=10*np.log10(p[0]),ball_dB=10*np.log10(p[1]),
                                    delta_first_dB=10*np.log10(p[0]/target[0]),delta_ball_dB=10*np.log10(p[1]/target[1])))
                Gsym=[]
                for n in (8,16):
                    z,e,G,q=fine.restrict(box,n,mask(n))
                    Gsym.append(d.rel(G,G.T))
                    np.savez(path(tag,f,n),z=z,e=e,G=G,q=q,geom=json.dumps(g))
                    del G
                tm=dict(geom=tag,GHz=f,dof=len(box.z),reciprocity=sym,cal_err=err,G8sym=Gsym[0],G16sym=Gsym[1],**d.runtime(t))
                d.dump(ck,dict(info=tm,echo=res))
                print('assembled',tm,flush=True)
                del box
            assert json.loads(str(np.load(path(tag,f,8))["geom"]))==g
            c=json.loads(ck.read_text())
            times.append(c['info']);echo+=c['echo']
    d.table(D/'assembly.csv',times)
    d.table(D/'echo.csv',echo)
if __name__=='__main__':setup()

