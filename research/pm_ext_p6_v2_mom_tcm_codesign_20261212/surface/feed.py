"""Finite-support impressed electric-field port on a single triangular strip.
The mesh remains intact. This changes the excitation and current functional,
and does not model a physical coaxial cable or a cut gap.
"""
from common import *
from pmchwt import sphere

def feed(m,center,axis,gap):
    """Integral (f_RWG.axis)/gap over the central axial band of width gap.
    Each split rectangle has two axial levels. The integrated density of z
    is linear on a triangle and normalized to 1. GL2 is exact after clipping.
    """
    r=(m.vertices[m.faces]-center)@axis
    lo=r.min(axis=1)
    hi=r.max(axis=1)
    length=hi-lo
    assert length.min()>0 and np.max(np.minimum(abs(r-hi[:,None]),abs(r-lo[:,None])))<1e-12
    wide_low=np.sum(abs(r-lo[:,None])<1e-12,axis=1)==2
    a=np.maximum(lo,-gap/2)
    b=np.minimum(hi,gap/2)
    ok=b>a
    w=np.maximum(0,b-a)
    test=np.zeros_like(r)
    for node in (-1/np.sqrt(3),1/np.sqrt(3)):
        z=(a+b+w*node)/2
        t=(z-lo)/length
        density=2*np.where(wide_low,1-t,t)/length
        test+=(z[:,None]-r)*(density*w/(4*gap))[:,None]
    out=np.zeros((len(m.edges),1))
    idx=(m.dof!=0)&ok[:,None]
    np.add.at(out[:,0],abs(m.dof[idx])-1,np.sign(m.dof[idx])*test[idx])
    return out

def main():
    tick=Cost()
    u,_=sphere(7)
    rows=[];fields={}
    c,v,_=engine.stations(CFG['g'])
    meshes=[(10,1),(14,2),(18,3),(22,4),(26,5),(30,6),(34,7),(38,8)]
    meshes+=[(i,4) for i in (10,14,18,26,30,34,38)]
    meshes+=[(22,j) for j in (1,2,3,5,6,7,8)]
    for n,w in meshes:
        m,b,_=engine.structure(CFG['g'],ns=n,width=w,kind='single')
        z=rwg.impedance(m,K)+engine.RS*rwg.mass(m)
        lu=la.lu_factor(z)
        f=rwg.field(m,K,.075*u).reshape(len(u)*3,-1)
        residual=REL(feed(m,c[0],v[0],1e-9),b)
        assert residual<1e-6
        for gap in (0.,.012,.024):
            t=b if gap==0 else feed(m,c[0],v[0],gap)
            j=la.lu_solve(lu,t)
            zp=(1/(t.T@j)).item()
            e=f@(j*zp)
            gamma=(zp-50+1j*TUNE)/(zp+50+1j*TUNE)
            tag=f'n{n}_w{w}_g{gap}'
            fields[tag]=e
            rows.append(dict(tag=tag,n=n,width=w,gap=gap,limit=residual,R=zp.real,X=zp.imag,
                             gamma_r=gamma.real,gamma_i=gamma.imag,Erms=RMS(e)))
    for r in rows:
        ref='n38_w8_g'+str(r['gap'])
        q=next(s for s in rows if s['tag']==ref)
        r.update(reference=ref,delta_Z=np.hypot(r['R']-q['R'],r['X']-q['X']),
                 delta_gamma=np.hypot(r['gamma_r']-q['gamma_r'],r['gamma_i']-q['gamma_i']),
                 delta_E=REL(fields[r['tag']],fields[ref]))
    table(DATA/'feed.csv',rows)
    np.savez_compressed(DATA/'feed.npz',**fields)
    dump(DATA/'feed_cost.json',tick.read())
if __name__=='__main__': main()
