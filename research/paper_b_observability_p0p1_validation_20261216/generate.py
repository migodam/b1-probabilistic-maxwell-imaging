"""Acquisition only. Never imported by the reconstruction process."""
from study import *
import acquire
from scipy.spatial.transform import Rotation
from copy import deepcopy
def material(j):
    rng=np.random.default_rng(16121601+j)
    u=rng.uniform
    p=(np.indices((64,)*3).reshape(3,-1).T+.5)/32-1
    q=(p-u(-.133,.133,3))@Rotation.random(random_state=rng).as_matrix()
    def ell(c,a,k=2,pt=q):return np.sum(np.abs((pt-np.asarray(c))/a)**k,axis=1)<=1.
    if j<3:
        big=ell(0,u([.57,.49,.44],[.70,.61,.55]),u(2,2.8))
        small=ell([u(.125,.189),u(-.11,-.02),u(.055,.12)],u(.205,.310,3),u(1.7,2.45))
        x=big*np.where(small,u(2.,3.16),u(.82,1.22))
    elif j<5:
        outer=ell(0,u([.60,.53,.48],[.69,.63,.59]),u(2.35,3.3))
        hole=ell([.05,-.071,.045],u([.31,.275,.20],[.421,.35,.30]),u(1.95,2.6))
        x=(outer&~hole)*u(1.21,1.90)
    elif j<8:
        a=ell([-.407,u(-.15,-.01),.075],u([.245,.30,.33],[.337,.447,.453]),u(1.95,2.9))
        b=ell([.413,u(.035,.15),-.06],u([.23,.28,.33],[.317,.395,.426]),u(1.77,2.6))
        x=a*u(1.19,2.03)+b*u(.89,1.72)
        if j==7:x+=ell([-.02,-.47,-.29],[.173,.193,.216])*u(1.21,1.66)
    else:
        l,m,w=q.T
        y=np.c_[l+u(.08,.161)*np.sin(6*m+.57),m+.128*np.sin(5*w),w+u(.11,.17)*np.sin(5*l-2*m)]
        x=(ell(0,[.616,.38,.472],u(2.17,2.58),y)|ell([.215,.278,.068],[.324,.336,.395],2.43))*u(1.20,1.80)*(1+.24*np.cos(5*m-3*l+1.4*j))
    assert 0<=x.min() and x.max()<=4
    return x.reshape(16,4,16,4,16,4).mean((1,3,5))
def truth():
    for p in ('truth','legal','waves'): (WORK/p).mkdir(exist_ok=True)
    dest=WORK/'truth/inputs.npz'
    if dest.exists():return
    assert (HOME/'FREEZE_ZH.md').exists()
    assert len(designs)==8
    X=np.stack([material(j) for j in range(10)])
    assert np.unique(X.reshape(10,-1),axis=0).shape[0]==10
    moves=np.zeros((11,12,4));elec=np.zeros((11,12,3,2))
    for j in range(1,11):
        rng=np.random.default_rng(16121700+j)
        moves[j]=rng.uniform(-1,1,(12,4));elec[j]=rng.uniform(-1,1,(12,3,2))
    rng=np.random.default_rng(16121801);shape=(11,10,4,20,10)
    noise=h.SIG*(rng.standard_normal(shape)+1j*rng.standard_normal(shape))
    safe(dest,x=X,moves=moves,elec=elec,noise=noise)
    (WORK/'logs/draws.txt').write_text(time.strftime('%Y-%m-%d %T %z')+' 10 materials and 10 assemblies generated after the freeze.\n')
def placement(n,moves):
    g=deepcopy(geo(n))
    for keys,ids in zip([('r','u','z','tilt'),('b','br','bz','bt')],[d.active,d.hidden]):
        for i,k in enumerate(keys):
            g[k]=(np.array(g[k])+moves[list(ids),i]*(1. if i==3 else .0003/(299792458./3.e9))).tolist()
    return g
def forward(job):
    n,a,f=job
    path=WORK/'waves'/f'{seq(n,a)}_{round(f*1000)}.npz'
    if path.exists():return
    with np.load(WORK/'truth/inputs.npz') as src:X=src['x'];g=placement(n,src['moves'][a])
    gap=d.clearance(g);assert gap>.0001
    t=d.clock();box=FastBox(g,f)
    z,r,s=acquire.fields(box,X,True)
    assert max(max(r),max(s))<1e-9
    c=d.runtime(t)
    safe(path,z=z,blank=box.zp,err=r,recip=s,gap=gap,edges=len(box.z),**c)
    return (path.name,round(c['sec'],2),round(c['cpu'],2),round(c['MiB']))
def measurement(job):
    from rugged import tang
    n,a=job
    if legal(n,a).exists():return
    with np.load(WORK/'truth/inputs.npz') as src:E=src['elec'][a];noise=src['noise'][a]
    h.plan=lambda nm,f:plan(n,f)
    y=[]
    for i,f in enumerate(h.FS):
        with np.load(WORK/'waves'/f'{seq(n,a)}_{round(1000*f)}.npz') as q:
            c=tang.full_circuit(n,f,E) if a else (*cfg(n,f),np.ones((20,4)))
            sy=ins.received(q['blank'],c)
            y.append(np.stack([ins.received(z,c)-sy for z in q['z']])+noise[:,i]/np.sqrt(c[2])[None,:,None])
    safe(legal(n,a),y=np.stack(y,axis=1))
    print(time.strftime('%T'),'measured',n,a,flush=True)
def run(njobs):
    truth()
    from fast import crosslib
    crosslib()
    import rugged
    todo=[('S1',0,3.6)]+[(n,a,f) for n,a in cases() for f in h.FS]
    with get_context('spawn').Pool(int(njobs)) as w:
        for row in w.imap_unordered(forward,todo,chunksize=1):
            if row:print(time.strftime('%T'),*row,flush=True)
            for n,a in cases():
                if not legal(n,a).exists() and all((WORK/'waves'/f'{seq(n,a)}_{round(1000*f)}.npz').is_file() for f in h.FS):measurement((n,a))
if __name__=='__main__':run(sys.argv[1])
