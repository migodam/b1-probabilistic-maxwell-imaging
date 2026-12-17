"""Paper B E2. Change geometry only, keep the exact S2 locked_plan for every row.

fields: 5 x 4 new RWG systems with the original feed model; S1/S2 use stored arrays.
imaging: audit the schedule of already scored blind wave packets, no inversion.
"""
from __future__ import annotations
import argparse, csv, json, os, shutil, sys
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
DATA=HERE/'data'
ABS=HERE.parent/'paper_b_absolute_spectrum_20261216'
P0=HERE.parent/'paper_b_observability_p0p1_validation_20261216'
OUT=Path(os.getenv('AUDIT_OUT',REPO/'.artifacts'/HERE.name)).resolve()
WORK=OUT/'abl_runtime'
TONES=(2700,3000,3150,3500)
ALL=('S1','roof_only','xy_only','xy_height','xy_angle','flat_top','S2')
INTERIOR=ALL[1:-1]
LOCK=json.loads((P0/'locked/designs.json').read_text())
def variants():
    """As in tap_tcm_hardware_codesign_flagship_20261213/ablate.py."""
    g0=LOCK['S1']['geometry']
    g=LOCK['S2']['geometry']
    untilted=dict(tilt=[0.]*4,bt=[0.]*8)
    level=dict(z=[0.]*4,bz=[0.]*8)
    return dict(S1=g0,roof_only=dict(g0,roof=g['roof']),
        xy_only=dict(g,roof=0.,**untilted,**level),xy_height=dict(g,roof=0.,**untilted),
        xy_angle=dict(g,roof=0.,**level),flat_top=dict(g,roof=0.),S2=g)

def write(name,rows):
    DATA.mkdir(parents=True,exist_ok=True)
    with (DATA/name).open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def geometry_table():
    # Explicit physical station records. Compare against d.stations in each solve.
    rows=[]
    L=299792458./3.e6
    for n,g in variants().items():
        for side,(axis,sign) in enumerate(((0,1),(1,1),(0,-1),(1,-1))):
            for col in range(3):
                j=3*side+col
                k=side if col==1 else 2*side+int(col==2)
                keys=('r','u','z','tilt') if col==1 else ('b','br','bz','bt')
                r,u,z,alpha=(float(g[key][k]) for key in keys)
                xyz=[0.,0.,z];xyz[axis]=sign*r;xyz[1-axis]=u if col==1 else u*(col-1)
                rows.append(dict(layout=n,schedule='locked_plan',schedule_layout='S2',strip=j,
                    role='driven' if col==1 else 'parasitic',x_mm=L*xyz[0],y_mm=L*xyz[1],z_mm=L*xyz[2],
                    tilt_deg=alpha,positive_tilt_toward='y' if axis==0 else 'x',
                    length_mm=.30*L,width_mm=.024*L,roof_center_dz_mm=g.get('roof',0.)*L,
                    wall_side=8,long_cells=14,width_cells=2))
    write('E2_ablation_geometry.csv',rows)
    return rows

def stage():
    # Imported legacy scripts expect writable neighbours for their caches.
    # Stage solver sources and scalar inputs only. No archive is a cache target.
    for origin,names in [(ABS,['core.py','integral.py']),
                         (P0,['spectra.py','study.py','locked/designs.json'])]:
        for name in names:
            dest=WORK/origin.name/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(origin/name,dest)
    for src in (P0/'src').rglob('*'):
        if src.is_file() and src.suffix in {'.py','.cpp','.npy','.json'}:
            dest=WORK/P0.name/src.relative_to(P0)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dest)

@lru_cache(None)
def kernel():
    os.environ.update(PB_ABSOLUTE=str(WORK/'cache'),PB_BASE_DATA=str(WORK/'reference'))
    sys.path.insert(0,str(WORK/ABS.name))
    import integral as rw
    import rugged
    assert WORK in Path(rw.__file__).parents
    assert WORK in Path(rw.rwg.__file__).parents
    return rw,rugged.tang

def solve(job):
    n,mhz=job
    dest=OUT/'fields'/f'ABL_{n}_{mhz}.npz'
    if dest.exists():
        with np.load(dest) as inp:
            assert int(inp['metal_edges'])==1968 and inp['dg8'].shape==(48,12,12)
        return n,mhz,'existing'
    rw,tang=kernel()
    d=rw.d;g=variants()[n];f=mhz/1000
    t0=d.clock()
    m,B,w=d.structure(g,8,14,width=2)
    assert len(m.edges)==1968 and B.shape==(1968,12) and w==768
    assert np.all(np.sum(abs(B),axis=0)==2) and d.clearance(g)>.0001
    Z,a,b,_=rw.matrix(m,w,8,14,2,f)
    Z+=d.RS*rw.rwg.mass(m)
    assert a==1152 and b==68
    z,i0,e0=rw.drive(Z,B)
    X,F,G,P=rw.coupled(m,f,8)
    z8,i1,e1=rw.drive(Z-X,B)
    q=2j*np.pi*f/(3*d.ETA)
    pol=P@i1
    E=F@i0
    V=F@i1+G@pol
    cross=rw.rel(z8-z,-q*E.T@(np.repeat(d.ball(8),3)[:,None]*V))
    assert cross<2.e-8
    def deriv(e):
        u=e.reshape(512,3,12)
        return -q*np.einsum('tki,tkj->tij',u,u)
    dz,dz8=map(deriv,(E,V))
    del X,F,G,P,E,V
    # The transverse feed vector moves rigidly with its strip. Its derivative
    # in co-moving RWG coefficients is zero. The rigid self block is invariant.
    geom=SimpleNamespace(m=m,g=g,wall=w,k=2*np.pi*f/3.)
    p=np.zeros((1536,12),complex);p[np.repeat(d.ball(8)>0,3)]=q*pol
    cat=np.hstack((i0,i1))
    W=np.empty((2,48,12,12),complex)
    for j in range(12):
        for r,(start,L,F) in enumerate(tang.one_strip(geom,j)):
            sl=slice(start,start+len(L))
            u=L@cat
            W[0,4*j+r]=i0[sl].T@u[:,:12]
            W[1,4*j+r]=i1[sl].T@(u[:,12:]-F.T@p)
    W+=W.transpose(0,1,3,2)
    del cat,F,p
    X,_,_,_=rw.coupled(m,f,16)
    z16,_,e16=rw.drive(Z-X,B)
    rec=max(rw.rel(v,v.T) for v in (z,z8,z16))
    assert rec<1e-8
    assert np.all(np.isfinite(W)) and W.shape==(2,48,12,12)
    meta=dict(layout=n,tag='ABL',MHz=mhz,wall=a,strip=b,metal_edges=len(m.edges),
              drive_error=max(e0,e1,e16),reciprocity=rec,material_identity=cross,**d.runtime(t0))
    rw.safe(dest,z=z,z8=z8,z16=z16,dz=dz,dz8=dz8,dg=W[0],dg8=W[1],check=max(e0,e1,cross),
            check16=e16,meta=json.dumps(meta),metal_edges=len(m.edges),stations=d.stations(g)[0],
            geometry=json.dumps(g))
    return n,mhz,meta

def fields(args):
    stage()
    (OUT/'fields').mkdir(exist_ok=True,parents=True)
    rw,tang=kernel()
    rw.crosslib();tang.lib()
    rows=geometry_table()
    for key,g in variants().items():
        xyz=[[r[k+'_mm'] for k in 'xyz'] for r in rows if r['layout']==key]
        np.testing.assert_allclose(rw.d.stations(g)[0]*(299792458./3e6),xyz,atol=1e-12)
        assert len(rw.d.structure(g,8,14,width=2)[0].edges)==1968
    jobs=[(n,f) for f in args.tones for n in args.names]
    if args.workers==1:
        for job in jobs:print(solve(job),flush=True)
    else:
        with get_context('spawn').Pool(args.workers) as pool:
            for result in pool.imap_unordered(solve,jobs):print(result,flush=True)

def checks():
    rows=geometry_table()
    records=[]
    for n in INTERIOR:
        for f in TONES:
            relpath=Path('fields')/f'ABL_{n}_{f}.npz'
            with np.load(OUT/relpath) as a:
                meta=json.loads(str(a['meta']))
                assert meta['layout']==n and meta['MHz']==f and meta['metal_edges']==1968
                assert meta['wall']==1152 and meta['strip']==68 and int(a['metal_edges'])==1968
                assert json.loads(str(a['geometry']))==variants()[n]
                assert meta['drive_error']<5.e-8 and meta['material_identity']<2.e-8
                xyz=[[r[k+'_mm'] for k in 'xyz'] for r in rows if r['layout']==n]
                np.testing.assert_allclose(a['stations']*(299792458./3e6),xyz,atol=1e-12)
                rec=[];minimum=[]
                for v,d in [('z',0),('z8',0),('z16',0),('dz',512),('dz8',512),('dg',48),('dg8',48)]:
                    b=a[v]
                    assert b.shape==((d,12,12) if d else (12,12)) and np.all(np.isfinite(b))
                    rec.append(np.linalg.norm(b-b.swapaxes(-1,-2))/np.linalg.norm(b))
                    if not d:minimum.append(np.linalg.eigvalsh((b+b.conj().T)/2).min())
                assert max(rec)<2.e-8
                assert np.isclose(max(rec[:3]),meta['reciprocity'],atol=1.e-14)
                records.append(dict(**meta,derivative_reciprocity=max(rec[3:]),
                    min_real_power_ohm=min(minimum),path=relpath.as_posix(),
                    input_design=f'{P0.name}/locked/designs.json',variant='ablation.py#variants',
                    kernel=f'{ABS.name}/integral.py',motion=f'{ABS.name}/motion_ie.py'))
    write('E2_ablation_field_audit.csv',records)

def echoes():
    """Do not change the plan. Test whether its support alone permits both echoes."""
    from scipy.spatial import ConvexHull
    import pb_ops as op
    records=[];state_rows=[]
    target=op.targets()
    for n in ALL:
        tag='ABL' if n in INTERIOR else 'RWG'
        for f in TONES:
            c,w=op.schedule('locked_plan','S2',f)
            p=op.powers(op.field(tag,n,f),f,c)
            fixed=w@p/20.
            u=p/target[f]
            # Normalized image of the dwell simplex after allocating .035
            # to each of the twenty slots. The desired point is (1,1).
            a=op.FLOOR/20.
            points=a*u.sum(axis=0)+(1.-len(c)*a)*u
            hull=ConvexHull(points)
            normals=hull.equations
            signed=normals[:,:2].sum(axis=1)+normals[:,2]
            k=int(np.argmax(signed))
            facet_max=signed[k]
            normal=normals[k,:2]
            bound=-normals[k,2]
            assert np.max(points@normal-bound)<1.e-9
            for j in range(len(c)):
                state_rows.append(dict(layout=n,MHz=f,schedule='locked_plan',schedule_layout='S2',
                    slot=j+1,word=op.code(c[j]),dwell=w[j],power_first=p[j,0],power_ball16=p[j,1],
                    u_first=u[j,0],u_ball16=u[j,1],vertex_first=points[j,0],vertex_ball16=points[j,1],
                    facet_residual=points[j]@normal-bound))
            edge=points[hull.simplices]
            v=edge[:,1]-edge[:,0]
            s=1.-edge[:,0]
            t=np.clip((s*v).sum(axis=1)/(v*v).sum(axis=1),0.,1.)
            dist=0. if facet_max<=0. else np.linalg.norm(s-t[:,None]*v,axis=1).min()
            ratio=fixed/target[f]
            eq=np.max(abs(ratio-1.))<=1.e-8
            if n=='S2':assert eq
            if eq:assert dist<2.e-8
            records.append(dict(layout=n,MHz=f,field_tag=tag,schedule='locked_plan',schedule_layout='S2',
                target_first=target[f][0],target_ball16=target[f][1],
                actual_first=fixed[0],actual_ball16=fixed[1],
                first_dB=10*np.log10(ratio[0]),ball16_dB=10*np.log10(ratio[1]),
                fixed_equal=int(eq),support_distance=dist,support_facet_max=facet_max,
                normal_first=normal[0],normal_ball16=normal[1],facet_bound=bound,
                support_feasible_if_reweighted=int(dist<=1.e-8),
                target_source=(op.SRC/'data/frozen_layout.json').relative_to(REPO).as_posix(),
                source=f'{"fields" if tag=="ABL" else "paper_b_absolute_spectrum_20261216/em"}/{tag}_{n}_{f}.npz'))
    write('E2_ablation_echo.csv',records)
    write('E2_ablation_echo_states.csv',state_rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['fields','checks','imaging','geometry','echoes'])
    parser.add_argument('--names',choices=ALL,nargs='+',default=INTERIOR)
    parser.add_argument('--tones',choices=TONES,type=int,nargs='+',default=TONES)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    if args.stage=='fields':fields(args)
    if args.stage=='geometry':geometry_table()
    if args.stage=='checks':checks()
    if args.stage=='echoes':echoes()
    if args.stage=='imaging':
        from abl_imaging import audit
        audit()
