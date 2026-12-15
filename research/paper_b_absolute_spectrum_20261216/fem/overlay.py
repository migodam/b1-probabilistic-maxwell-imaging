"""Common refinement of a piecewise-linear field trace and the alternate RT0 diagonal."""
from reaction import *
from functools import lru_cache

@lru_cache(None)
def cut(marker):
    t=np.array(marker,dtype=float);tri=np.eye(3)
    if np.min(t)>=0:return ((0,tri),)
    if np.max(t)<=0:return ((1,tri),)
    out=[]
    for side,sign in enumerate([1.,-1.]):
        z=t*sign
        poly=[]
        for i in range(3):
            j=(i+1)%3
            if z[i]>=0:poly.append(tri[i])
            if z[i]*z[j]<0:
                f=z[i]/(z[i]-z[j])
                poly.append((1-f)*tri[i]+f*tri[j])
        for i in range(1,len(poly)-1):
            out.append((side,np.stack([poly[0],poly[i],poly[i+1]])))
    assert abs(sum(abs(np.linalg.det(x)) for _,x in out)-1.)<1.e-13
    return tuple(out)

def refine(a,r,strip,alt=True):
    m=a.m
    ns=int(m['ns']);nw=int(m['nw'])
    c,u,w=directions(a,r)
    ids=np.sort(m['foil'][r],axis=1)
    x=a.nodal[ids]
    step=int(round(np.sqrt(len(x)/strip.n)))
    uv=((x-c)@np.stack([u,w],axis=1)/[.30/ns,.024/nw]+[0 if a.half else ns//2,nw//2])*step
    assert np.max(abs(uv-np.rint(uv)))<2.e-7
    uv=np.rint(uv).astype(int)
    i,j=np.floor(uv.mean(axis=1)/step).astype(int).T
    du=uv[:,:,0]-i[:,None]*step;dv=uv[:,:,1]-j[:,None]*step
    flip=alt & ((i+j+(ns//2 if a.half else 0))%2==1)
    mkr=np.where(flip[:,None],step-du-dv,du-dv)
    spans=[]
    for f,marker in enumerate(mkr):
        for side,ref in cut(tuple(marker)):
            spans.append((f,2*(i[f]*nw+j[f])+side,ref))
    idx,orig,bary=map(np.asarray,zip(*spans))
    tiny=bary@x[idx]
    measure,grad=fe.gradients(x)
    area=measure[idx]*abs(np.linalg.det(bary))
    err=np.max(abs(np.bincount(orig,weights=area)/strip.area-1))
    assert err<5.e-9,err
    # First-order shape functions have values bary @ L at the subtriangle vertices.
    L=fe.whitney(grad)[idx]
    W=(bary@L.reshape(len(idx),3,9)).reshape(-1,3,3,3)
    anchors=c+strip.tri[orig]@np.stack([u,w])
    sign=strip.H.sum(2)
    slot=np.where(sign!=0,np.argmax(abs(strip.H),axis=2),-1)
    F=(tiny[:,:,None,:]-anchors[:,None,:,:])*sign[orig,None,:,None]/(2*strip.area)
    ir=fe.encode(ids,len(a.nodal));ii=np.searchsorted(a.edges,ir)
    ix=np.where(a.edges[np.minimum(ii,len(a.edges)-1)]==ir,ii,-1)
    local=slot[orig]
    cross=fe.scatter(fe.local_mass(W,F,area),ix[idx],local,a.nd,strip.na)
    resist=fe.scatter(fe.local_mass(F,F,area)*RS,local,local,strip.na,strip.na)
    # Check the sheet term a second way, over unsplit macrotriangles.
    basis=(strip.tri[:,:,None,:]-strip.tri[:,None,:,:])*sign[:,None,:,None]/(2*strip.area)
    directly=fe.scatter(fe.local_mass(basis,basis,np.full(strip.n,strip.area))*RS,slot,slot,strip.na,strip.na)
    defect=rel(resist.toarray(),directly.toarray())
    assert defect<5.e-9,defect
    load=(ids[idx],orig,bary.mean(axis=1)*area[:,None]/strip.area)
    summary=dict(trace_faces=len(ids),macro_faces=strip.n,subfaces=len(idx),
        split=int(sum(np.bincount(idx)>1)),area=err,sheet=defect)
    return cross,resist,load,summary

def replace(a,alt=True):
    a.alternate=alt
    strip=Strip(a)
    T,R,loads,summary=zip(*(refine(a,r,strip,alt) for r in range(12)))
    a.T=sp.hstack(T,format='csc')
    a.R=sp.block_diag(R,format='csc')
    a.B=np.kron(np.eye(12),strip.feed[:,None])
    a.rhs=np.vstack([np.zeros((a.nd,12)),-a.B]).astype(complex)
    a.overlay_loads=loads
    a.overlay_meta=dict(trace_faces=sum(t['trace_faces'] for t in summary),macro_faces=sum(t['macro_faces'] for t in summary),
        subfaces=sum(t['subfaces'] for t in summary),split=sum(t['split'] for t in summary),
        area=max(t['area'] for t in summary),sheet=max(t['sheet'] for t in summary))
    return a
