"""No test-object measurements or labels are available to this design stage."""
import design as d,hardware as h,model
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
from pathlib import Path
def candidates():
    gs=[d.array_geo(),d.array_geo(r=.166,tilt=[40,35,-40,-35],z=[.012,.035,-.011,-.035]),d.array_geo(r=[.238,.146,.238,.15],tilt=[0,46,0,39],z=[0,.032,0,-.031])]
    rng=np.random.default_rng(1312121)
    for i in range(16):
        rr=rng.uniform(.145,.196,4)
        til=rng.choice([-1,1],4)*rng.uniform(6,48,4)
        if i in [1,2,4,5,10,12]:rr[[0,2]]=.238;til[[0,2]]=0
        g=d.array_geo(r=rr,tilt=til,z=rng.uniform(-.05,.05,4),
            bz=rng.uniform(-.025,.025,8),bt=rng.uniform(-10,10,8))
        if i%2:g['roof']=-.008*(1+i%3)
        gs.append(g)
    for i in range(8):
        g=d.array_geo(r=rng.uniform(.16,.22,4),tilt=rng.uniform(-34,34,4),z=rng.uniform(-.045,.045,4),
            b=rng.uniform(.204,.255,8),br=rng.uniform(.11,.13,8),bz=rng.uniform(-.042,.042,8),bt=rng.uniform(-15,15,8))
        g['roof']=-.008
        gs.append(g)
    return {('S1' if not i else 'G%02d'%i):g for i,g in enumerate(gs) if d.clearance(g)>.009}
def hull(ps):
    scale=np.mean(ps[0],axis=0)
    eq=np.vstack([ConvexHull(p/scale).equations for p in ps])
    sol=linprog([0,0,-1],np.c_[eq[:,:2],np.ones(len(eq))],-eq[:,2],bounds=[(0,None),(0,None),(None,None)],method='highs')
    if not sol.success:return np.zeros(2),-999
    return sol.x[:2]*scale,sol.x[-1]
def probe(a,f):
    z=a[0];zb,e=d.material(a,d.ball(round((len(a[1])/3)**(1/3))))
    p=h.powers(z,zb,f,h.CODES)
    return p,zb,e
def run(gs,n=5,level='main'):
    base={};rows=[]
    for name,g in gs.items():
        if name=='S1' or name.startswith('G'):
            aa=[];ff=[];b0=[]
            for f in h.FS:
                a=model.model(name,f,n,level,g)
                p,zb,e=probe(a,f)
                if name=='S1':base[f]=p
                r=0 if f==3 else np.arange(len(h.CODES))%16
                ps=p*h.GAIN**4 if f==3 else h.powers(a[0],zb,f,h.CODES,r,h.GAIN)
                ctr,radius=hull([base[f],p,ps]);ff.append(round(float(radius),4))
                l,ix=h.states(f,d.CODES,0)
                J=d.jac(e,h.drive(zb,l,ix)[1],a[-1])/h.SIG
                aa.append(J)
                b0.append(d.jac(e,(2*np.sqrt(50)*np.linalg.inv(zb+np.eye(12)*(50+h.tune(f))))[None,:,d.hidden],a[-1])/h.SIG)
                del a
            J=d.real(np.vstack(aa));H=d.real(np.vstack(b0))
            s,V=d.la.eigh(J.T@J)
            ev=np.maximum(s,0)
            odd=(J.reshape(len(J),-1,n)[:,:,:n//2]-J.reshape(len(J),-1,n)[:,:,::-1][:,:,:n//2]).reshape(len(J),-1)/np.sqrt(2)
            row=dict(name=name,margin=min(ff),radii=ff,rank=int(np.sum(ev*.01*n**3>=1)),odd=int(np.sum(d.la.svdvals(odd)*.1*np.sqrt(n**3)>=1)),phi=np.log1p(ev*.01*n**3).sum(),transfer=np.linalg.norm((H@V)/np.sqrt(ev+4))/np.linalg.norm(H),gap=d.clearance(g),roof=g.get('roof',0))
            print('SCREEN',row,flush=True);rows.append(row)
            d.table(d.DATA/f'screen_{level}_{n}.csv',rows)
if __name__=='__main__':
    gs=candidates();print('geometries',list(gs),flush=True)
    d.dump(d.DATA/'candidates.json',gs)
    run(gs)

