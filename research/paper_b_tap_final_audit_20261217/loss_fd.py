"""Independent finite differences for the sign of loss. Solve the mixed metal/volume equations directly."""
from pb_ops import *
import gapfield as g
def solve(n):
    g.setup();t=stat()
    f=3500;freq=f/1000;k=2*np.pi*freq/3.;q=1j*k/g.d.ETA
    (nw,ns,width),m,P,w,_=g.mesh('LOSS',n)
    Z=g.eq.matrix(m,w,nw,ns,width,freq)[0]+g.d.RS*g.eq.rwg.mass(m)
    Z=(Z.T+Z)*.5
    xyz,h,ix,LU,G=g.volume(freq,8,True)
    U=g.eq.rwg.field(m,k,xyz).reshape(1536,-1)[ix]*h**1.5
    chi0=g.d.ball(8)
    c,w=schedule('locked_plan',n,f)
    ld=loads(f,c)[0]
    M=np.block([[Z,-q*U.T],[-U,-G[ix]]])
    src=np.vstack([P,np.zeros((len(ix),12))])
    def forward(chi):
        lhs=M.copy()
        lhs[np.diag_indices(len(M))]+=np.r_[np.zeros(len(Z)),1./np.repeat(chi,3)[ix]]
        z=la.inv(src.T@la.solve(lhs,src,check_finite=False))
        return port(z,ld)[0][:,A,B],z
    # Direct, uncompressed tangent from fresh solves (no archived dz arrays).
    zc,cur,e,r=g.excite(Z,P)
    z,_,_,E,*_=g.loaded(m,Z,P,freq,8,True,cur)
    J=port(z,ld)[1]
    chi=chi0*(1.-.2j)
    ref=forward(chi)[1]
    rows=[]
    for axis,phase in [('real',1.),('loss',-1j)]:
        dx=chi0*np.cos(np.arange(512)*.8)*phase
        dz=-q*E.T@(np.repeat(dx,3)[:,None]*E)
        ds=.5*(J.swapaxes(1,2)@dz@J)[:,A,B]
        for step in [1.e-3,1.e-4]:
            def diff(s):return forward(chi+s*dx)[0]
            fd=(diff(step)-diff(-step))/(2*step)
            rows.append(dict(layout=n,MHz=f,axis=axis,step=step,z_rel=relative(z,ref),wave_rel=relative(fd,ds),
                opposite_sign_rel=relative(fd,-ds),**cost(t)))
            print(rows[-1],flush=True)
        assert rows[-1]['wave_rel']<5e-5 and rows[-1]['z_rel']<1e-8
    return rows
if __name__=='__main__':
    from multiprocessing import get_context
    g.mirror();g.setup();g.eq.crosslib()
    with get_context('spawn').Pool(2) as pool:results=pool.map(solve,LABEL)
    write('E4_loss_fd.csv',[row for table in results for row in table])
