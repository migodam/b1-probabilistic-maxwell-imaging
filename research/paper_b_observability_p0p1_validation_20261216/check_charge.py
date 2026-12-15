"""Additional 16-cube calibration readouts and independent differences of the corrected matrices."""
from charge import *
import em_volume as vol
from copy import deepcopy
def finite(n,lv,f=3150):
    t0=d.clock();parent='L'+lv[1:];a=Charge(n,parent)
    seq=np.sin(np.arange(48)*7.31+.4)
    if n=='S1':seq.reshape(12,4)[:,2:]=0
    m=a.m
    acc=[]
    vv=sum((et.strip_motion(a,r)*seq[4*r:4*r+4][None,:,None]).sum(1) for r in range(12))
    for side in [-1.,1.]:
        eps=2.e-4*side
        pack=deepcopy(m);pack['xyz']+=eps*vv
        for r in range(12):
            ang=np.pi/180*seq[4*r+3]*eps
            shift=eps*seq[4*r:4*r+3]@m['move'][r]
            pack['ctr'][r]+=shift
            pack['v'][r]=m['v'][r]*np.cos(ang)+m['w'][r]*np.sin(ang)
            pack['w'][r]=m['w'][r]*np.cos(ang)-m['v'][r]*np.sin(ang)
            ids=np.unique(pack['foil'][r])
            w=m['xyz'][ids]-m['ctr'][r]
            pack['xyz'][ids]=pack['ctr'][r]+(w@m['v'][r])[:,None]*pack['v'][r]+(w@m['w'][r])[:,None]*pack['w'][r]
        b=Charge(n,parent,mesh=pack)
        b.delta,_,_=corrections(b)
        acc.append(b.solve(f,fe.sphere())[0]);del b
    q=fe.load(fe.path(n,lv,f,'sphere'))
    err=d.rel((acc[1]-acc[0])/(2*eps),np.einsum('i,ijk->jk',seq,q['dg']))
    a.delta,_,_=corrections(a)
    dx=fe.sphere()*np.cos(np.arange(512)*.79+.6);epsm=2e-5
    if n=="S1":dx=.5*(dx+dx.reshape(64,8)[:,::-1].ravel())
    fd=(a.solve(f,fe.sphere()+epsm*dx)[0]-a.solve(f,fe.sphere()-epsm*dx)[0])/(2*epsm)
    derr=d.rel(fd,np.einsum('i,ijk->jk',dx,q['dz']))
    return dict(layout=n,solver=lv,GHz=f/1000,material=derr,geometry=err,**d.runtime(t0))
class Ball(Charge):
    def assemble(self,f,x):
        return super().assemble(f,np.zeros(512))+1j*(2*np.pi*f/3000)/fe.ETA*vol.shift(self,self.mass)
def ball(n,lv):
    parent='L'+lv[1:];a=Ball(n,parent)
    a.delta,_,_=corrections(a)
    C,metrics=vol.mass16(a);a.mass=vol.matrix(a,C)
    for f in fe.TONES:
        p=fe.path(n,lv,f,'sphere16')
        if p.exists():continue
        z,_,_,info=a.solve(f,vol.ball16())
        assert info['energy_error']<1e-6
        fe.save(p,z=z,x=vol.ball16(),meta=json.dumps({**info,**metrics}))
        print(n,lv,f,info['solver_elapsed_s'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='fd':
        rows=[]
        for lev in sys.argv[2:]:
            for n in ('S1','S2'):
                rows.append(finite(n,lev));print(rows[-1],flush=True)
                record('charge_derivatives.csv',rows)
    else:
        for lev in sys.argv[1:]:
            for n in ('S1','S2'):ball(n,lev)
