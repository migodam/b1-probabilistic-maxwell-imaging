"""Cross-geometry calibration backgrounds. Angles and strips come from Pillar 2.
Only manufactured calibration backgrounds are used. No reconstruction data.
"""
import os,sys,json,time
from pathlib import Path
from itertools import product
import numpy as np
import scipy.linalg as la
HERE=Path(__file__).resolve().parent
P=HERE.parents[1]/'tap_tcm_hardware_codesign_flagship_20261213'
sys.path.insert(0,str(P))
import design as d, hardware as h
OUT=Path(os.environ.get('B2_OUT',HERE/'data'))
OUT.mkdir(parents=True,exist_ok=True)
N=8
T=320.
F=tuple(h.FS)
SOURCE=json.loads((d.DATA/'geometry.json').read_text())
SIG=h.SIG
scale=.1*N**1.5/SIG
def cname(shape,arm,m,f,bg='air'):
    return f'{shape}_{arm}_{m}_{round(1000*f)}_{bg}'
def apertures(arm,m):
    g=SOURCE['S1' if arm=='S' else 'S2']
    c,v,w=d.stations(g)
    if m==8:
        pick=[0,1,4,5,7,8,9,10]  # 0,-y at +x; 5,+x at +y; 8,+y at -x; 9,-x at -y
        c,v,w=[a[pick] for a in (c,v,w)]; active=[pick.index(i) for i in d.active]
    elif m==16:
        c=np.vstack([c,[[.307,0,0],[0,.307,0],[-.307,0,0],[0,-.307,0]]])
        v=np.vstack([v,np.tile([0.,0.,1.],(4,1))])
        w=np.vstack([w,[[0.,1.,0.],[1.,0.,0.]]*2])
        active=list(d.active)
    else:
        assert m==12; active=list(d.active)
    return c,v,w,active
def mesh(shape,arm,m):
    """Build a symmetric 24-gon or use the parent wall triangles; install finite strips."""
    c,v,w,_=apertures(arm,m)
    margin=.15*abs(v)+.012*abs(w)
    pairs=np.max(abs(c[:,None]-c[None,:])-margin[:,None]-margin[None,:],axis=-1)
    sep=min((np.eye(m)+pairs).min(),(abs(c)-margin-.12).max(1).min())
    if shape=='poly':
        # Cylinder inscribed polygon, 24x8 side quads, 4 radial bands on each cap.
        s=24;h0=.28;radius=.36
        sep=min(sep,h0-max(abs(c[:,2])+margin[:,2]),radius*np.cos(np.pi/s)-max(la.norm(abs(c[:,:2])+margin[:,:2],axis=1)))
        vv=[];ff=[]
        def add(p):
            vv.append(p);return len(vv)-1
        def ring(z,r):
            return [add([r*np.cos(t),r*np.sin(t),z]) for t in (np.arange(s)*2*np.pi/s)]
        def strip(a,b,down=False,parity=0):
            for j in range(s):
                k=(j+1)%s
                if (j+parity)%2==0:tr=[[a[j],a[k],b[k]],[a[j],b[k],b[j]]]
                else:tr=[[a[j],a[k],b[j]],[a[k],b[k],b[j]]]
                ff.extend([t[::-1] if down else t for t in tr])
        rings=[ring(z,radius) for z in np.linspace(-h0,h0,9)]
        for j in range(8):strip(rings[j],rings[j+1],parity=j)
        for sg,out in ((1,rings[-1]),(-1,rings[0])):
            for u in [3,2,1]:
                inn=ring(sg*h0,radius*u/4)
                strip(out,inn,down=sg<0,parity=u);out=inn
            mid=add([0,0,sg*h0])
            for j in range(s):
                tri=[out[j],out[(j+1)%s],mid];ff.append(tri[::-1] if sg<0 else tri)
    else:
        roof=-.009 if shape=='roof' else 0.
        wall,_,_=d.structure({'roof':roof},nw=8,ns=14,kind='wall',width=2)
        vv=wall.vertices.tolist();ff=wall.faces.tolist()
        sep=min(sep,(.5*d.DIMS-abs(c)-margin+[0,0,roof]).min())
    assert sep>.0001,(shape,arm,m,sep)
    wall_test=d.rwg.Mesh(vv,ff)
    assert len(wall_test.edges)*2==len(ff)*3
    # Each strip has its own vertices. Identical local triangulation and port convention to design.structure.
    feed=[]
    for j in range(m):
        base=len(vv)
        for i in range(15):
            for t in range(3):
                vv.append(c[j]+.30*v[j]*(i/14-.5)+.024*w[j]*(t/2-.5))
        for i,t in product(range(14),range(2)):
            l=base+i*3+t;b=l+3;top=l+1;corner=b+1
            ff.extend([[l,b,corner],[l,corner,top]] if (i+t)%2==0 else [[l,b,top],[b,corner,top]])
        feed.append([base+7*3+i for i in range(3)])
    mm=d.rwg.Mesh(vv,ff)
    B=np.zeros((len(mm.edges),m));emap={tuple(uv):k for k,uv in enumerate(mm.edges)}
    for j,ids in enumerate(feed):
        for l,r in zip(ids[:-1],ids[1:]):
            a=emap[(l,r)];B[a,j]=np.sign((mm.centers[mm.minus[a]]-mm.centers[mm.plus[a]])@v[j])
    assert np.all(abs(B).sum(0)==2)
    if m==12 and shape!='poly':
        g=dict(SOURCE['S1' if arm=='S' else 'S2'],roof=roof)
        ref,refB,_=d.structure(g,nw=8,ns=14,width=2)
        assert np.array_equal(refB,B) and np.array_equal(mm.vertices,ref.vertices) and np.array_equal(mm.faces,ref.faces)
    return mm,B,sep
class Box:
    fields=d.Box.fields
    def __init__(self,shape,arm,m,f):
        self.m,self.b,self.sep=mesh(shape,arm,m)
        self.k=2*np.pi*f/3;self.q=1j*self.k/d.ETA
        self.z=d.rwg.impedance(self.m,self.k)+d.RS*d.rwg.mass(self.m)
        self.lu=la.lu_factor(self.z)
        v=la.lu_solve(self.lu,self.b)
        self.zp=la.inv(self.b.T@v)
        self.j=v@self.zp
def calibration(bg):
    coord,_=d.grid(N)
    if bg=='air':return np.zeros(N**3)
    if bg=='uniform':return np.full(N**3,.45)
    assert bg=='offset'
    return np.where(la.norm(coord-[.02,-.01,.035],axis=1)<=.077,3.,.25)
def compute(shape,arm,m,f):
    s=d.clock();box=Box(shape,arm,m,f)
    multi=shape=='box' and m==12
    a=(*box.fields(N,multi),box.q)
    X=['air','uniform','offset'] if multi else ['air']
    rows=[]
    for bg in X:
        key=cname(shape,arm,m,f,bg)
        x=calibration(bg)
        if bg=='air': z,e=a[:2];res=0.
        else:
            z,e=d.material(a,x)
            res=la.norm(e-a[1]-a[2]@(np.repeat(x,3)[:,None]*e))/la.norm(a[1])
        fd=0.
        if multi:
            rng=np.random.default_rng(115)
            u=rng.normal(size=len(x));u/=la.norm(u)
            ix=np.array(d.active)
            def read(w):return np.eye(m)-100*la.inv(w+(50+h.tune(f))*np.eye(m))
            step=1.e-3
            approx=(read(d.material(a,x+step*u)[0])-read(d.material(a,x-step*u)[0]))/(2*step)
            iw=2*np.sqrt(50)*la.inv(z+(50+h.tune(f))*np.eye(m))
            der=d.jac(e,iw[None],box.q)@u
            fd=d.rel(approx[np.triu_indices(m)],der)
        row=dict(key=key,edges=len(box.z),mm_gap_lower=box.sep*299.792458/3,
                 recip=d.rel(box.z,box.z.T),recip_port=d.rel(z,z.T),Rmin=la.eigvalsh(z.real)[0],
                 solve=res,fd_if_box12=fd,**d.runtime(s))
        assert row['Rmin']>0 and max(row['recip'],row['recip_port'],res)<1.e-10 and fd<1.e-5,row
        np.savez_compressed(OUT/(key+'.npz'),z=z,e=e,q=box.q,x=x,row=json.dumps(row))
        rows.append(row)
        print(key,row,flush=True);s=d.clock()
    return rows
def run():
    rows=[]
    for m,shape in [(12,'box'),(12,'roof'),(12,'poly'),(8,'box'),(16,'box')]:
        for arm,f in product('ST',F):
            key=cname(shape,arm,m,f)
            bgs=['air','uniform','offset'] if (shape,m)==('box',12) else ['air']
            files=[OUT/(cname(shape,arm,m,f,bg)+'.npz') for bg in bgs]
            if '--resume' in sys.argv and all(p.exists() for p in files):
                rows.extend(json.loads(str(np.load(p)['row'])) for p in files)
            else:rows.extend(compute(shape,arm,m,f))
            d.table(OUT/'assemblies.csv',rows)
if __name__=='__main__':run()

