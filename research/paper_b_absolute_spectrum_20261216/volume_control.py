"""Resolution of the volume operator at unchanged 512 material parameters."""
from integral import *
def children():
    ids=np.indices((16,16,16)).reshape(3,-1).T//2
    return ids@[64,8,1]
def scatter(f):
    x=d.ball(8)[children()]
    ids=np.flatnonzero(x>0)
    k=f*2*np.pi/3
    points,h0=d.grid(16)
    nn=31
    offset=(np.indices((16,)*3).reshape(3,-1).T@[nn*nn,nn,1])
    r=(np.indices((31,)*3).reshape(3,-1).T-15)*h0
    dy=d.dyad(r,k)*h0**3
    a=k*h0*(3/(4*np.pi))**(1/3);j=31**3//2
    dy[j]=np.eye(3)*((2/3)*(np.cos(a)+a*np.sin(a))-1-1j*(k*h0)**3/(6*np.pi))
    def G(rows):
        return dy[j+offset[rows,None]-offset[ids][None,:]].transpose(0,2,1,3).reshape(-1,3*len(ids))
    V=-G(ids);V.flat[::len(V)+1]+=1./np.repeat(x[ids],3)
    lu=la.lu_factor(np.asfortranarray(V),overwrite_a=True)
    return x,ids,lu,G
def one(f):
    if all(srcpath(t,n,f).is_file() for t,n in product(['V16','VM16'],ARP)):return
    k=f*2*np.pi/3;q=1j*k/d.ETA
    x,ids,lu,G=scatter(f)
    p,h0=d.grid(16)
    for t,n in product(['V16','VM16'],ARP):
        if srcpath(t,n,f).exists():continue
        start=d.clock();m,B,w=make(n,8,14,2,t=='VM16')
        Z,_,_,_=matrix(m,w,8,14,2,f);Z+=d.RS*rwg.mass(m)
        z,i,err=drive(Z,B)
        def src(row):return rwg.field(m,k,p[row]).reshape(-1,len(m.edges))*h0**1.5
        F=src(ids)
        X=la.lu_solve(lu,F)
        Z-=q*F.T@X
        b,L,e1=drive(Z,B)
        pol=X@L
        del Z,X,F
        Y=[];E=[]
        for rows in np.array_split(np.arange(len(p)),24):
            s=src(rows);Y.append(s@L+G(rows)@pol);E.append(s@i)
        Y=np.vstack(Y);E=np.vstack(E)
        check=rel(b-z,-q*E.T@(np.repeat(x,3)[:,None]*Y))
        assert check<1e-8 and rel(pol,(np.repeat(x,3)[:,None]*Y).reshape(-1,3,12)[ids].reshape(-1,12))<1.e-8
        def deriv(v):
            cell=-q*np.einsum('uki,ukj->uij',v.reshape(-1,3,12),v.reshape(-1,3,12))
            out=np.zeros((512,12,12),complex)
            np.add.at(out,children(),cell)
            return out
        ref=get('RWG' if t=='V16' else 'Match',n,f)
        assert rel(z,ref['z'])<1.e-10
        safe(srcpath(t,n,f),z=z,z8=b,dz=deriv(E),dz8=deriv(Y),z16=ref['z16'],check=max(err,e1,check),meta=json.dumps(d.runtime(start)))
        print(t,n,f,d.runtime(start),flush=True)
if __name__=='__main__':
    for f in [3.5,3.,3.15,2.7]:one(f)
