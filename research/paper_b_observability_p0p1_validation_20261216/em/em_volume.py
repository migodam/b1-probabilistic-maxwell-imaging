"""Exact cellwise integration of the archived 16^3 calibration ball on a fixed field space."""
from em_fem import *
from em_enrich import Enriched
from itertools import combinations
def ball16():
    coord=(np.indices((16,16,16)).reshape(3,-1).T-7.5)*.015
    offset=(np.indices((7,7,7)).reshape(3,-1).T-3)*.015/7
    return 1.5*(norm(coord[:,None]+offset,axis=2)<=.075).sum(axis=1)/343.

def splitting():
    unit=np.eye(4);M=(unit[:,None]+unit[None,:])*.5
    corner=np.array([M[i] for i in range(4)])
    options=[]
    for i in (1,2,3):
        j,k=[t for t in range(1,4) if t!=i]
        c=[M[0,j],M[0,k],M[i,k],M[i,j]]
        middle=np.stack([[M[0,i],M[j,k],c[r-1],c[r]] for r in range(4)])
        options.append(np.concatenate((corner,middle)))
    return np.stack(options)

def mass16(a):
    cell=a.cell
    tets=a.tet[a.first:];pts=a.nodal[tets]
    weights=np.zeros((len(pts),8,4,4))
    hit=np.zeros(len(pts),bool)
    for opt in splitting():
        shifted=opt[None]@pts[:,None]
        inside=np.max(np.ptp(shifted,axis=2),axis=(1,2))<.015000001
        weights[inside&~hit]=opt
        hit|=inside
    assert hit.all()
    shifted=weights@pts[:,None]
    loc=shifted.mean(axis=2)
    ijk=np.floor(loc/.015+8).astype(int)
    sub=256*ijk[:,:,0]+16*ijk[:,:,1]+ijk[:,:,2]
    assert np.max(abs(shifted-(ijk[:,:,None,:]-7.5)*.015))<.00750001
    volumes=abs(np.linalg.det(shifted[:,:,1:]-shifted[:,:,:1]))/6.
    assert np.max(abs(volumes/a.vol[a.first:,None]-1./8))<1.e-10
    covered=np.bincount(sub.ravel(),weights=volumes.ravel(),minlength=4096)
    truth=np.full(4096,.015**3)
    if a.half:truth.reshape(-1,16)[:,:8]=0
    assert np.max(abs(covered-truth))<1.e-12
    V=whitney(a.grad[a.first:])
    R=(weights@V.reshape(len(V),1,4,-1)).reshape(-1,4,6,3)
    mats=local_mass(R,R,volumes.ravel()).reshape(len(pts),8,6,6)
    err=rel(mats.sum(axis=1),a.localM[a.first:])
    assert err<1.e-10
    contrast=np.einsum('tg,tgij->tij',ball16()[sub],mats)
    return contrast,dict(mass16_integral_error=err,mass16_vol_error=np.max(abs(covered-truth)))

def matrix(a,C):
    ix=a.ix[a.first:]
    return scatter(C,ix,ix,a.nd,a.nd)

def shift(a,m):
    return sp.block_diag((m,sp.csc_matrix((a.nstrip,a.nstrip))),format='csc')

class Ball16(System):
    def __init__(self,arm,lvl):
        super().__init__(arm,lvl)
        tic=start()
        C,self.metrics=mass16(self)
        self.patch=matrix(self,C)
        self.patch_time=timer(tic)
    def assemble(self,f,x):
        return super().assemble(f,np.zeros(512))+1j*(2*np.pi*f/3000)/ETA*shift(self,self.patch)

class EnrichedBall16(Ball16,Enriched):
    """Integrate on Enriched's own tetrahedra while preserving its exact strip trace."""

def system16(arm,lvl):
    if lvl in ('L2p','L4','L2r'):return EnrichedBall16(arm,lvl)
    return Ball16(arm,lvl)

def background16(arm,lvl,tones=TONES,keep=False):
    a=system16(arm,lvl)
    for f in tones:
        t=start()
        b=load(path(arm,lvl,f,'empty'))
        fields=load(RUN/'fields'/path(arm,lvl,f,'empty').name)
        z,E,j,meta=a.solve(f,ball16())
        fac=2 if a.half else 1
        check=-fac*(2j*np.pi*f/3000/ETA)*fields['E'].T@(a.patch@E)
        rec=rel(z-b['z'],check)
        report=dict(arm=arm,level=lvl,frequency_mhz=f,background='sphere16',**meta,**a.metrics,
                  build_s=a.build_time['elapsed_s']+a.patch_time['elapsed_s'],
                  build_cpu_s=a.build_time['cpu_s']+a.patch_time['cpu_s'],
                  two_background_error=rec,**timer(t))
        assert max(report[k] for k in ('residual','energy_error','two_background_error','reciprocity'))<1.e-6
        save(path(arm,lvl,f,'sphere16'),z=z,x=ball16(),frequency_mhz=f,arm=arm,level=lvl,background='sphere16',
             eta=ETA,rs=RS,meta=json.dumps(report))
        if keep:save(RUN/'fields'/path(arm,lvl,f,'sphere16').name,E=E,j=j)
        print(arm,lvl,f,'sphere16',z[0,0],'err',rec,'sec',report['elapsed_s'],'MiB',report['peak_mib'],flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--level',nargs='+',choices=('L1','L2','L3','L2p'),default=['L3'])
    p.add_argument('--arm',nargs='+',default=['S1','S2'])
    p.add_argument('--tone',nargs='+',type=int,default=TONES)
    p.add_argument('--fields',action='store_true')
    args=p.parse_args()
    for level in args.level:
        for arm in args.arm:background16(arm,level,args.tone,args.fields)
