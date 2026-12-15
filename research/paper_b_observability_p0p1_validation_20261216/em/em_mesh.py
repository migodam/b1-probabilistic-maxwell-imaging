"""Body-fitted tetrahedral outer chamber, embedded finite strips, structured 8^3 ROI."""
from em_base import *
import itertools,argparse

def repair(pos,tets,ne,foil,central,chamber):
    """Repair a near-coplanar interior sliver while preserving every boundary triangle."""
    def signed(el):
        return np.linalg.det(pos[el[:,1:]]-pos[el[:,0,None]])/6.
    vols=signed(tets)
    assert np.all(vols>=-1.e-15)
    jobs=[]
    protected=np.unique(np.r_[tets[ne:].ravel(),foil.ravel(),central.ravel(),chamber.ravel()])
    for it in np.where(vols<1.e-13)[0]:
        simplex=tets[it]
        candidates=[]
        for node in np.setdiff1d(simplex,protected):
            star=tets[(tets==node).any(axis=1)]
            a,b,c=pos[simplex[simplex!=node]]
            normal=np.cross(b-a,c-a)
            normal=normal/np.linalg.norm(normal)
            old=pos[node].copy()
            for step in (5.e-4,-5.e-4,2.e-4,-2.e-4,1.e-4,-1.e-4):
                pos[node]=old+step*normal
                candidates.append((signed(star).min(),node,old,pos[node].copy()))
            pos[node]=old
        score,node,before,after=max(candidates,key=lambda r:r[0])
        assert score>1.e-12
        pos[node]=after
        jobs.append(dict(tet=int(it),node=int(node),was=vols[it],better=score,before=before.tolist(),after=after.tolist()))
    assert np.min(signed(tets))>1.e-13
    return jobs


def build(arm,lvl):
    import gmsh
    tic=start();spec=geom(arm);half=arm=='S1'
    h,ns,nw,refine=LEVELS['L2' if lvl=='L2r' else lvl]
    resolution=3 if lvl=='L2r' else 2
    gmsh.initialize(readConfigFiles=False)
    gmsh.model.add(arm)
    geo=gmsh.model.geo
    mes=gmsh.model.mesh
    for k,v in [('General.Terminal',0),('General.NumThreads',1),('Mesh.MeshSizeExtendFromBoundary',0),
                ('Mesh.MeshSizeMax',h),('Mesh.MeshSizeMin',.002),('Mesh.Algorithm',6),('Mesh.Algorithm3D',1),
                ('Mesh.Optimize',1),('Mesh.Smoothing',0),('Mesh.RandomFactor',1.e-9),('Mesh.RandomSeed',412)]:
        gmsh.option.setNumber(k,v)
    vertices={};segments={};counts={}
    def point(x):
        key=tuple(np.round(x,12))
        if key not in vertices:vertices[key]=geo.addPoint(*x,h)
        return vertices[key]
    def line(i,j):
        if (i,j) not in segments:
            k=geo.addLine(i,j);segments[i,j]=k;segments[j,i]=-k
        return segments[i,j]
    def outline(ids,steps=None):
        ids=list(ids)
        edges=[line(i,j) for i,j in zip(ids,ids[1:]+ids[:1])]
        if steps is not None:
            for eid,n in zip(edges,steps):
                assert counts.setdefault(abs(eid),n)==n
        return geo.addCurveLoop(edges)
    def quad(ids,n=None,m=None,side="Right"):
        steps=None if n is None else [n,m,n,m]
        face=geo.addPlaneSurface([outline(ids,steps)])
        if steps:geo.mesh.setTransfiniteSurface(face,side,list(ids))
        return face
    def ring(z,a,b):
        return [point((x*a,y*b,z)) for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]]
    def sides(lo,hi,nt=None,nz=None):
        return [quad([lo[i],lo[(i+1)%4],hi[(i+1)%4],hi[i]],nt,nz,"Left" if i<2 else "Right") for i in range(4)]
    outlo=ring(0 if half else -.28,.38,.33);outhi=ring(.28,.38,.33)
    wall=sides(outlo,outhi)
    if spec['roof']:
        apex=point((0,0,.28+spec['roof']))
        wall.extend(quad([outhi[i],outhi[(i+1)%4],apex]) for i in range(4))
    else:wall.append(quad(outhi))
    n=8*refine;nz=(4 if half else 8)*refine
    lo=ring(0 if half else -.12,.12,.12);hi=ring(.12,.12,.12)
    rside=sides(lo,hi,n,nz);rtop=quad(hi,n,n,"Left");rbot=quad(lo,n,n,"Left")
    rboundary=[*rside,rtop,-rbot]
    rloop=geo.addSurfaceLoop(rboundary)
    roi=geo.addVolume([rloop])
    geo.mesh.setTransfiniteVolume(roi,lo+hi)
    mirror=[]
    if half:
        annulus=geo.addPlaneSurface([outline(outlo),outline(lo[::-1])])
        mirror=[annulus,rbot]
        boundary=geo.addSurfaceLoop([*wall,-annulus,*[-f for f in rside],-rtop])
        outer=geo.addVolume([boundary])
    else:
        wall.append(-quad(outlo))
        outer=geo.addVolume([geo.addSurfaceLoop(wall),rloop])
    # The field trace refines every edge of a surface-current triangle.
    strip=[];bottom=[]
    for center,v,w in zip(spec['ctr'],spec['v'],spec['w']):
        ids=[point(center+a*v+b*w) for a,b in ((0 if half else -.15,-.012),(.15,-.012),
                 (.15,.012),(0 if half else -.15,.012))]
        strip.append(quad(ids,resolution*(ns//2 if half else ns),resolution*nw))
        if half:bottom.append(abs(line(ids[0],ids[3])))
    for key,nseg in counts.items():geo.mesh.setTransfiniteCurve(key,nseg+1)
    geo.synchronize()
    mes.embed(2,strip,3,outer)
    if half:mes.embed(1,bottom,2,annulus)
    wallnear={'L1':.014,'L2':.010,'L3':.0075,'L2r':.0065}[lvl]
    distance=mes.field.add('Distance')
    mes.field.setNumbers(distance,'SurfacesList',strip)
    mes.field.setNumber(distance,'Sampling',40)
    size=mes.field.add('Threshold')
    for tag,value in [('InField',distance),('SizeMin',wallnear),('SizeMax',h),('DistMin',.002),('DistMax',.002+(h-wallnear)/.70)]:
        mes.field.setNumber(size,tag,value)
    mes.field.setAsBackgroundMesh(size)
    mes.generate(3)
    tag,xyz,_=mes.getNodes()
    pos=xyz.reshape(-1,3)
    reverse=np.full(tag.max()+1,-1,np.int32);reverse[tag]=np.arange(len(tag))
    def cells(dim,group):
        celltype=4 if dim==3 else (2 if dim==2 else 1)
        return np.vstack([reverse[mes.getElementsByType(celltype,abs(g))[1]].reshape(-1,dim+1) for g in group])
    exterior=cells(3,[outer]);interior=cells(3,[roi])
    chamber=cells(2,wall)
    central=cells(2,mirror) if mirror else np.zeros((0,3),np.int32)
    foil=np.stack([cells(2,[s]) for s in strip])
    gmsh.finalize()
    ne=len(exterior);tets=np.vstack((exterior,interior))
    assert np.min(tets)>=0 and np.max(tets)<len(pos)
    repairs=repair(pos,tets,ne,foil,central,chamber)
    volume=abs(np.linalg.det(pos[tets[:,1:]]-pos[tets[:,0,None]]))/6.
    exact=np.prod(SIZE)*(.5 if half else 1)+.76*.66*spec['roof']/3.
    assert abs(volume.sum()-exact)<1e-10,(volume.sum(),exact)
    center=pos[interior].mean(axis=1)
    which=np.floor(center/.03+4).astype(int)
    loc=64*which[:,0]+8*which[:,1]+which[:,2]
    offset=(which-3.5)*.03
    assert np.max(abs(pos[interior]-offset[:,None]))<.0150001
    fills=np.bincount(loc,weights=volume[ne:],minlength=512)
    expected=np.ones(512)*.03**3
    if half:expected.reshape(-1,8)[:,:4]=0.
    assert np.max(abs(fills-expected))<1.e-11,(len(loc),fills.min(),fills.max())
    def face_id(f):
        i,j,k=np.sort(f,axis=-1).reshape(-1,3).astype(np.int64).T
        return (i*len(pos)+j)*len(pos)+k
    mesh_faces=tets[:,np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])]
    ids,ct=np.unique(face_id(mesh_faces),return_counts=True)
    assert np.max(ct)==2
    assert np.array_equal(ids[ct==1],np.sort(face_id(np.vstack((chamber,central)))))
    assert np.all(np.isin(face_id(foil),ids[ct==2]))
    diag=dict(arm=arm,level=lvl,gmsh_version=gmsh.__version__,vertices=len(pos),ne=ne,roi_tets=len(interior),
             ntet=len(tets),strip_triangles=foil.shape[1],wall_triangles=len(chamber),volume=volume.sum(),
             min_volume=volume.min(),repairs=repairs,max_cell_volume_err=np.max(abs(fills-expected)),**timer(tic))
    print(diag,flush=True)
    save(mesh_path(arm,lvl),xyz=pos,tet=tets,foil=foil,mirror=central,wall=chamber,cell=loc,
         ns=ns,nw=nw,refine=refine,meta=json.dumps(diag),**spec)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--level',nargs='+',default=list(LEVELS));p.add_argument('--arm',nargs='+',default=['S1','S2'])
    a=p.parse_args()
    for level,arm in itertools.product(a.level,a.arm):build(arm,level)
