"""Exact algebraic decomposition of the loaded material derivative."""
from compare import *
def cross(I,H,K,w):
    x=np.einsum('ija,pjk->ipak',I,H,optimize=True)
    v=np.einsum('ipak,ikb->iabp',x,K,optimize=True)[:,h.U[0],h.U[1]].reshape(-1,512)
    return (.5*AMP/h.SIG)*np.repeat(np.sqrt(w),10)[:,None]*v
def per(t,r,n,bg):
    rows=[];v=[];ref=[];states=[]
    for f,new,old in zip(FOUR,getraw(t,n,bg),getraw(r,n,bg)):
        m=plan(n,f)[2];j=new['current'];i=old['current']
        z=new['z']-old['z']
        c=(1j*np.trace(z.imag)/12)*np.eye(12)
        a=1j*np.diag(np.diag(z.imag))
        delta=[z.real,c,a-c,1j*z.imag-a]
        f0=old['dz'];f1=new['dz']
        parts=[]
        for u in delta:
            u=-np.linalg.solve(new['loaded'],u@i)
            parts.append(cross(u,f0,i,m)+cross(j,f1,u,m))
        parts.append(cross(j,f1-f0,i,m))
        parts=np.array(parts)
        diff=new['J']-old['J']
        q=rel(parts.sum(0),diff)
        assert q<1.e-8,q
        v.append(parts);ref.append(old['J'])
        info0=la.norm(diff.reshape(20,-1),axis=1)**2
        states.append(dict(layout=n,solver=t,reference=r,background='sphere' if bg else 'empty',GHz=f,
            mean_diag_X=c[0,0].imag,sd_diag_X=np.std(np.diag(z.imag)),check=q,
            largest_state=int(info0.argmax()+1),largest_share=info0.max()/info0.sum(),top3_share=np.sort(info0)[-3:].sum()/info0.sum(),
            min_loaded=old['sv'][:,-1].min(),min_updated=new['sv'][:,-1].min(),loaded_norm=np.mean(la.norm(j,axis=(-1,-2)))))
    for j,f in enumerate([*FOUR,0]):
        p=v[j] if j!=4 else np.concatenate(v,axis=1)
        dz=p.sum(axis=0);base=ref[j] if j!=4 else np.vstack(ref)
        q=la.norm(dz)
        row=dict(solver=t,reference=r,layout=n,background='sphere' if bg else 'empty',GHz=f,J=q/la.norm(base))
        for k,a in zip(['resistance','meanX','diagX','offX','open'],p):
            row[k]=np.vdot(dz,a).real/q**2;row[k+'_norm']=la.norm(a)/la.norm(base)
        rows.append(row)
    return rows,states
def main():
    a=[];b=[]
    series=[(k,'RWG') for k in ['A2','A5','A6','A7','P6','P7','L2r','C2r','Match','D7']]+[('P6','A6'),('P7','A7'),('P7','P6'),('D7','Match')]
    for t,r in series:
        if not has(t) or not has(r):continue
        for n,g in product(ARP,[0,1]):
            q,z=per(t,r,n,g)
            a+=q;b+=z
    record('channels.csv',a);record('concentration.csv',b)
if __name__=='__main__':main()
