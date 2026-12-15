"""Exterior radiation of the integral cavity. The PEC limit is a leakage control."""
from integral import *
from compare import getraw,stack,info
def plane(m,k,I,n):
    z,w=np.polynomial.legendre.leggauss(n)
    theta=2*np.pi*np.arange(2*n)/(2*n)
    t=np.sqrt(1-z*z)[:,None]*np.exp(1j*theta[None,:])
    u=np.stack([t.real,t.imag,np.broadcast_to(z[:,None],t.shape)],axis=2).reshape(-1,3)
    w=np.repeat(w,2*n)*np.pi/n
    V=np.concatenate([rwg.plane(m,k,np.ascontiguousarray(r))@I for r in np.array_split(u,10)])
    V-=u[:,:,None]*np.sum(u[:,:,None]*V,axis=1,keepdims=True)
    return np.sqrt(w[:,None,None]*d.ETA)*k/(4*np.pi)*V
def run(n,f,nw):
    folder=WORK/'wall';folder.mkdir(exist_ok=True)
    dest=folder/f'{n}_{stamp(f)}_{nw}.json'
    if dest.exists():return read(dest)
    t=d.clock()
    m,B,w=make(n,nw,14,2,True)
    Z,a,b,S=matrix(m,w,nw,14,2,f);M=rwg.mass(m)
    Z[a:,a:]+=d.RS*M[a:,a:]
    states=[];rows=[]
    for r in [0.,.075,.15,.30]:
        G=Z.copy();G[:a,:a]+=r*M[:a,:a]
        z,i,err=drive(G,B);del G
        if r==.15:assert rel(z,get({8:'Match',10:'Wall10',12:'Wall12'}[nw],n,f)['z'])<1e-8
        heat=np.mean((i[:a].conj().T@M[:a,:a]@i[:a]).diagonal().real)*r
        sheet=np.mean((i[a:].conj().T@M[a:,a:]@i[a:]).diagonal().real)*d.RS
        states.append(i)
        rows.append(dict(layout=n,GHz=f,wall=nw,ohm=r,power=np.diag(z).real.mean(),film=sheet,wall_heat=heat))
    V=plane(m,2*np.pi*f/3.,np.hstack(states),13)
    U=plane(m,2*np.pi*f/3.,np.hstack(states),9)
    for y,v,u in zip(rows,np.split(V,4,axis=2),np.split(U,4,axis=2)):
        floor=V[:,:,:12]
        exposed=la.norm(v)**2/12
        lost=y['power']-y['film']-y['wall_heat']
        y.update(leak_power=exposed,residual_power=lost,quadrature=abs(exposed-la.norm(u)**2/12),
              sheet_difference=la.norm(v-floor)**2/12,interference=np.vdot(floor,v-floor).real/6,energy_gap=abs(exposed-lost)/y['power'],**d.runtime(t))
        assert y['energy_gap']<1.e-4
    d.dump(dest,rows);print(n,f,nw,rows[2]['leak_power'],rows[2]['sheet_difference'],d.runtime(t),flush=True)
    return rows
def wallpairs():
    rows=[]
    for k in ['2','2r']:
        for n,bg in product(ARP,[0,1]):
            tags=['D'+k,'W'+k,'Match','Mpec']
            source=[getraw(t,n,bg) for t in tags]
            row=dict(level=k,layout=n,background='sphere' if bg else 'empty')
            for g in ['port','active','J','total','odd','loss','X']:
                y=[stack(z,g) for z in source] if g not in ['total','odd'] else [info(t,n,bg)[g][-1] for t in tags]
                if g=='odd' and n=='S1':continue
                u,v,w,q=y
                ref=la.norm(w)
                row.update({g+'_normal':la.norm(u-w)/ref,g+'_pec':la.norm(v-q)/ref,
                   g+'_wall_delta':la.norm((u-v)-(w-q))/ref,g+'_fe':la.norm(u-v)/ref,g+'_ie':la.norm(w-q)/ref})
            if n=='S1':
                for key in ['normal','pec','wall_delta','fe','ie']:row['odd_'+key]=''
            rows.append(row)
    record('wall_difference.csv',rows)
if __name__=='__main__':
    rows=[]
    for n,f,nw in [('S2',3.5,k) for k in [8,10,12]]+[(n,f,8) for n,f in product(ARP,FOUR) if (n,f)!=('S2',3.5)]:
        rows+=run(n,f,nw)
    record('radiation.csv',rows);wallpairs()
