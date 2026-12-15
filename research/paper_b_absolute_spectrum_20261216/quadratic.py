"""Same air mesh, foil, wall, and circuit. Curl-free edge enrichment in the material box."""
from roi import *
import mechanical,em_volume
import gc
EN=WORK/'enhanced'
EN.mkdir(exist_ok=True)
def cells(a,f,E):
    U=et.scatter_vertex(E,a.iq)
    y=np.zeros((512,12,12),complex)
    np.add.at(y,a.cell,U.transpose(0,2,1)@(a.mq@U))
    y*=(-2j*np.pi*f/3000/fe.ETA)
    if a.half:y.reshape(64,8,12,12)[:,:4]=y.reshape(64,8,12,12)[:,7:3:-1]
    return y
def patch16(a,basis):
    pts=a.nodal[a.tet[a.first:]]
    weights=np.zeros((len(pts),8,4,4));hit=np.zeros(len(pts),bool)
    for opt in em_volume.splitting():
        shifted=opt[None]@pts[:,None]
        inside=np.max(np.ptp(shifted,axis=2),axis=(1,2))<.015000001
        weights[inside&~hit]=opt;hit|=inside
    assert hit.all()
    shifted=weights@pts[:,None]
    ijk=np.floor(shifted.mean(axis=2)/.015+8).astype(int)
    sub=ijk@[256,16,1]
    assert np.max(abs(shifted-(ijk[:,:,None,:]-7.5)*.015))<.00750001
    vols=abs(np.linalg.det(shifted[:,:,1:]-shifted[:,:,:1]))/6.
    values=(weights@basis.reshape(len(pts),1,4,-1)).reshape(-1,4,12,3)
    mats=fe.local_mass(values,values,vols.ravel()).reshape(len(pts),8,12,12)
    assert rel(mats.sum(1),a.mq)<1e-10
    return np.einsum('tg,tgij->tij',em_volume.ball16()[sub],mats)
def enriched(n,l):
    a=full.setup(n,l,branch='A')
    a.iq,a.mq,ng,B=local(a)
    zero=sp.csc_matrix((ng,ng));a.nd+=ng
    def scatter(M):
        T=fe.scatter(M,a.iq,a.iq,a.nd,a.nd);T.eliminate_zeros()
        return T
    extra=a.mq.copy();extra[:,:6,:6]=0
    a.M=sp.block_diag([a.M,zero],format='csc')+scatter(extra)
    a.K=sp.block_diag([a.K,zero],format='csc')
    a.G=sp.block_diag([a.G,zero],format='csc')
    a.T=sp.vstack([a.T,sp.csc_matrix((ng,a.nstrip))]).tocsc()
    extra16=patch16(a,B)
    for bg,x in [('sphere',a.mq*d.ball(8)[a.cell,None,None]),('sphere16',extra16)]:
        trial=scatter(x)
        assert sp.linalg.norm(trial[:-ng,:-ng]-a.patches[bg])<1e-9
        a.patches[bg]=trial
    a.support=np.unique(np.concatenate([p.indices for p in a.patches.values()]))
    a.branch='Q'
    print('additional potentials',n,ng,'total',a.nd,'interior support',len(a.support),flush=True)
    return a
def output(n,l,f,bg):return EN/f'{n}_{l}_{f}_{bg}.npz'
def main(n,l):
    full.OUT=EN;full.outpath=output;full.et.cells=cells
    a=enriched(n,l);t='Q'+l
    for f in full.TONES:
        if (EN/'log'/f'{n}_{t}_{f}.json').exists():continue
        full.solve_batch(a,f,False)
        gc.collect()
    del a;gc.collect()
    mechanical.OUT=EN;mechanical.outpath=output
    # All motion support lies outside the ROI. The first components of E
    # and the foil currents suffice for the geometry tangent on this branch.
    mechanical.setup=lambda n,l,branch:full.setup(n,l,branch='A')
    if not (EN/'dg'/f'{n}_{t}.json').is_file():mechanical.compute(n,l,branch='Q')
    for f in FOUR:
        y={}
        for bg,k in [('empty',''),('sphere','8'),('sphere16','16')]:
            p=output(n,t,stamp(f),bg);data=load(p)
            y['z'+k]=data['z']
            if k!='16':
                y['dz'+k]=data['dz'];y['dg'+k]=load(EN/'dg'/p.name)['dg']
        if l=='6':
            raw=get('Q6',n,f)
            y['replay']=max(rel(y[k],raw[k]) for k in ['z','z8','dz','dz8'])
            assert y['replay']<1e-7
        safe(srcpath('P'+l,n,f),**y)
if __name__=='__main__':
    for l in sys.argv[1:] or ['7']:
        for n in ARP:
            main(n,l);gc.collect()
