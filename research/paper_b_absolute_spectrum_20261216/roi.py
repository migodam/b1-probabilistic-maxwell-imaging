"""Internal quadratic scalar potentials added only in the 8^3 material box."""
from core import *
sys.path.insert(0,str(ROOT/'fem'))
import full
import em_fem as fe
import em_enrich as en
import em_tangent as et
import scipy.sparse as sp
from dispersion import factor
SOL=WORK/'fem'
def local(a):
    # Gradients of edge bubbles, all traces zero at the outer ROI surface.
    ix=a.ix[a.first:];mask=np.zeros(a.nd+1,dtype=bool)
    mask[ix]=True;mask[a.ix[:a.first]]=False;mask[-1]=False
    ig=np.where(mask,np.cumsum(mask)-1,-1)[ix]
    ng=mask.sum()
    g=a.grad[a.first:];vol=a.vol[a.first:]
    edges=np.where(ig>=0,a.nd+ig,-1)
    basis=np.concatenate((fe.whitney(g),en.bubbles(g)),axis=2)
    mass=fe.local_mass(basis,basis,vol);idx=np.c_[ix,edges]
    assert rel(mass[:,:6,:6],a.localM[a.first:])<1e-13
    return idx,mass,int(ng),basis
def field_metric(a,U,basis):
    E=basis.swapaxes(-1,-2)@U[:,None,:,:]
    avg=np.zeros((512,3,12),complex)
    np.add.at(avg,a.cell,E.mean(axis=1)*a.vol[a.first:,None,None])
    return avg/(.03**3)
def one(n,l):
    a=full.setup(n,l,branch='A')
    idx,ml,ng,basis=local(a);nf=a.nd+ng
    for f in FOUR:
        tag='Q'+l
        if srcpath(tag,n,f).exists():continue
        j=FOUR.index(f);t=d.clock();q=2j*np.pi*f/(3*d.ETA)
        T=sp.vstack([a.T,sp.csc_matrix((ng,a.nstrip))])
        X=sp.block_diag(list(a.local['dynamic'][j]),format='csc')
        base=a.K/(q*d.ETA**2)+a.G+q*a.M
        base=sp.block_diag([base,sp.csc_matrix((ng,ng))],format='csc')
        rhs=np.vstack((np.zeros((nf,12),complex),-a.B))
        new={};local0=ml.copy();local0[:,:6,:6]=0.
        for bg in [0,1]:
            material=ml*d.ball(8)[a.cell,None,None] if bg else np.zeros_like(ml)
            add=fe.scatter(local0+material,idx,idx,nf,nf)
            D=sp.bmat([[base+q*add,-T],[-T.T,-a.R-1j*X]],format='csc')
            op=factor(D);sol=op(rhs)
            u=la.inv(a.B.T@sol[nf:]);E=sol[:nf]@u
            er=rel(D@sol,rhs)
            z=u*(1+int(a.half));assert er<1e-7
            U=et.scatter_vertex(E,idx)
            dz=np.zeros((512,12,12),complex)
            np.add.at(dz,a.cell,U.transpose(0,2,1)@(ml@U))
            dz*=-q
            avg=field_metric(a,U,basis)
            mid=-q*(.03**3)*(avg.transpose(0,2,1)@avg)
            if a.half:
                for item in [dz,mid]:item.reshape(64,8,12,12)[:,:4]=item.reshape(64,8,12,12)[:,7:3:-1]
            s='8' if bg else ''
            new['z'+s]=z;new['dz'+s]=dz;new['mean'+s]=mid
            if not bg:U0=U
            else:
                C=-q*(1+int(a.half))*np.sum(U0.transpose(0,2,1)@(material@U),axis=0)
                cross=rel(z-new['z'],C);assert cross<1e-7
            print(n,tag,f,bg,er,d.runtime(t),flush=True)
            del op,sol,D
        safe(srcpath(tag,n,f),**new,ng=ng,check=cross,meta=json.dumps(d.runtime(t)))
if __name__=='__main__':
    for n in ARP:one(n,sys.argv[1] if len(sys.argv)>1 else '6')
