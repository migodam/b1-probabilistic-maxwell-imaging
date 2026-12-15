"""Local gradient enrichment on the same tetrahedra; no change of strip edges or current basis."""
from em_fem import *

def bubbles(g):
    m,n=g.shape[:2]
    i,j=np.triu_indices(n,1);e=np.arange(len(i))
    G=np.zeros((m,n,len(i),3))
    G[:,i,e]=g[:,j];G[:,j,e]=g[:,i]
    return G

def distances(x,m):
    ans=np.full(len(x),np.inf)
    for c,v,w in zip(m['ctr'],m['v'],m['w']):
        d=x-c
        d-=np.clip(d@v,-.15,.15)[:,None]*v+np.clip(d@w,-.012,.012)[:,None]*w
        ans=np.minimum(ans,norm(d,axis=1))
    return ans

class Enriched(System):
    def __init__(self,arm,level):
        tic=start()
        parent={'L2p':'L2','L4':'L3','L2r':'L2r'}[level]
        super().__init__(arm,parent)
        self.level=level
        x=self.nodal;m=self.m;nd=self.nd;vertex=len(x)
        ends=np.stack([self.edges//vertex,self.edges%vertex],axis=1)
        pick=distances(x[ends].mean(axis=1),m)<=.024
        boundary=np.unique(np.r_[m['wall'].ravel(),self.tet[self.first:].ravel()])
        pick[np.isin(ends,boundary).any(axis=1)]=False
        ng=int(pick.sum())
        extra=np.r_[np.where(pick,np.cumsum(pick)-1,-1),-1]
        ig=extra[self.ix].astype(np.int32)
        self.ig=np.where(ig>=0,nd+ig,-1)
        self.nd0=nd;self.nd=nd+ng
        assert np.all(ig[self.first:]<0)
        local=np.flatnonzero(np.any(ig>=0,axis=1))
        g=self.grad[local];vol=self.vol[local]
        N=whitney(g);G=bubbles(g)
        mix=scatter(local_mass(N,G,vol),self.ix[local],ig[local],nd,ng)
        gradM=scatter(local_mass(G,G,vol),ig[local],ig[local],ng,ng)
        self.M=sp.bmat([[self.M,mix],[mix.T,gradM]],format='csc')
        zero=sp.csc_matrix((ng,ng))
        self.G=sp.block_diag([self.G,zero],format='csc')
        self.K=sp.block_diag([self.K,zero],format='csc')
        # The p=2 functions have only a linear, zero-mean moment on their own edge.
        # As gradients of globally continuous functions their curl is exactly zero.
        def ids(e):
            idx=np.searchsorted(self.edges,e)
            return np.where(self.edges[np.minimum(idx,len(self.edges)-1)]==e,idx,-1)
        tc=[];si=[];sj=[];offset=0
        for r,tri in enumerate(m['foil']):
            tri=np.sort(tri,axis=1)
            v,w,c=m['v'][r],m['w'][r],m['ctr'][r]
            s=x[tri];area,gf=gradients(s)
            dof,feed,F=strip_basis(s,v,w,c,self.half,int(m['ns']),int(m['nw']))
            si.append(extra[ids(encode(tri,vertex))])
            sj.append(np.where(dof>=0,dof+offset,-1))
            tc.append(local_mass(bubbles(gf),F,area))
            offset+=len(feed)
        extraT=scatter(np.vstack(tc),np.vstack(si),np.vstack(sj),ng,self.nstrip)
        self.T=sp.vstack((self.T,extraT),format='csc')
        self.rhs=np.vstack((np.zeros((self.nd,12)), -self.B)).astype(complex)
        self.build_time=timer(tic)
