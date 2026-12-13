"""All lossless 12-to-12 empty matches, post hoc. No fitted data enter the bound."""
from common import *
from point import transformer
from hardware import tune

def power(z):
    s,u=la.eigh((z.real+z.real.T)/2)
    assert s[0]>0
    return (u*np.sqrt(s))@u.T,(u/np.sqrt(s))@u.T

def canonical(z,z0):
    r,q=power(z0)
    b=q@(z-z0)@q
    return b@la.inv(2*np.eye(len(b))+b)

def physical(c,z0):
    r,q=power(z0)
    return z0+2*r@c@la.inv(np.eye(len(c))-c)@r

def norm(a):return la.svdvals(a)[0]

def bound(z,z0,p,p0):
    c,k=canonical(z,z0),canonical(p,p0)
    sr,sp=la.svdvals(c),la.svdvals(k)
    assert max(sr[0],sp[0])<=1+1e-10
    # Spectral bound on the radial Cayley chart of the EMPTY metal.
    gap=la.norm(sr-sp)
    # The actual port readout uses the common series matcher and 50-ohm reference.
    r,q=power(z0)
    d=(50+tune(FREQ))*np.eye(12)
    left=.5*(norm(q@(z0+d))+sp[0]*norm(q@(d-z0.conj())))
    right=norm((z+d)@la.inv(z+z0.conj())@r)
    full_lb=50*gap/(left*right)
    gain=la.norm(full(z)-full(z0))
    a=transformer(p0,z0)
    tr=z0+a.T@(p-p0)@a
    v=canonical(tr,z0)
    assert REL(la.svdvals(v),sp)<1e-9
    assert la.norm(full(z)-full(tr))>=full_lb-1e-10
    assert REL(z,physical(c,z0))<1e-10
    return dict(gap=gap,relative=gap/la.norm(sr),left=left,right=right,full_abs=full_lb,
                signal=gain,full_rel=full_lb/gain,canonical_achieved=REL(v,c),
                transformer_rel=REL(full(tr)-full(z0),full(z)-full(z0)),
                min_dissipation=validate(tr)['rzmin'],reference_norm=sr[0],point_norm=sp[0]),c,k,tr

def ensemble(ar):
    # One fixed matcher for all six objects. Unitary on matrix space is a relaxation.
    c=np.stack([ar[key+'_strip'] for key in IDS])
    k=np.stack([ar[key+'_point'] for key in IDS])
    single=np.linalg.norm([la.norm(la.svdvals(x)-la.svdvals(y)) for x,y in zip(c,k)])
    def block(a,b):
        return la.norm(la.svdvals(np.vstack(a))-la.svdvals(np.vstack(b)))
    gram=lambda a:a.reshape(len(IDS),-1).T
    x,y=gram(c),gram(k)
    rx,ry=la.qr(x,mode='economic')[1],la.qr(y,mode='economic')[1]
    procrustes=np.sqrt(max(0.,la.norm(x)**2+la.norm(y)**2-2*la.svdvals(rx@ry.conj().T).sum()))
    per,sh,sv,pr=np.array([single,block(c,k),block(c.transpose(0,2,1),k.transpose(0,2,1)),procrustes])/la.norm(x)
    return dict(individual=per,stacked_rows=sh,stacked_cols=sv,arbitrary_unitary=pr,
                best=max(per,sh,sv,pr),gram_gap=REL(y.conj().T@y,x.conj().T@x))
def main(name):
    timer=Cost()
    p=load(DATA/(name+'_cross_point8.npz'))
    a=load(DATA/(name+'_cross_wave.npz'))
    lo=load(DATA/(name+'_cross_point.npz'))
    tableout=[];ar={}
    for i,key in enumerate(IDS):
        ref=load(OFFLINE/(name+'_'+key+'.npz'))
        z,z0=ref['z'],ref['z0']
        w,w0=p[key+'_P8'],p['z0']
        for kind,target in [('PMCHWT8',z),('match14',a[key+'_wave14'])]:
            row,c,k,tr=bound(target,z0,w,w0)
            # Display perturbations from changing either numerical order; these are not rigorous continuum error bars.
            row['point_gap']=REL(canonical(lo[key+'_P6'],lo['z0']),k)
            row['metal_gap']=REL(canonical(a[key+'_wave14'],z0),canonical(z,z0))
            tableout.append(dict(id=key,reference=kind,**row))
            if kind=='PMCHWT8':
                ar[key+'_point'],ar[key+'_strip'],ar[key+'_transformed']=k,c,tr
        print(key,round(float(row['relative']),5),round(float(row['full_rel']),5))
    table(DATA/(name+'_invariants.csv'),tableout)
    np.savez_compressed(DATA/(name+'_invariants.npz'),**ar)
    dump(DATA/(name+'_invariants.json'),dict(**ensemble(ar),**timer.read()))

if __name__=='__main__': main(sys.argv[1])
