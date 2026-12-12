"""Local complex poles and real-frequency PL-TCM current tracking.
Chebyshev continuation for spatial EFIE only; series reactances extended
as the ideal L or C implied by their sign at the center frequency.
"""
from common import *
from numpy.polynomial import chebyshev as cheb
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigs, LinearOperator
import design as d

WIDTH=.12
def resistance(load,t):
    x=load.imag
    return load.real+1j*np.where(x>=0,x*(1+t),x/(1+t))
def resdiff(load,t):
    x=load.imag
    return 1j*np.where(x>=0,x,-x/(1+t)**2)
def eval_series(coeff,t,derivative=False):
    # Apply Clenshaw to a tiny identity, then combine matrix coefficients by BLAS.
    q=len(coeff)
    basis=cheb.chebder(np.eye(q))/WIDTH if derivative else np.eye(q)
    w=cheb.chebval(t/WIDTH,basis)
    return (w@coeff.reshape(q,-1)).reshape(coeff.shape[1:])
class Study:
    def __init__(self,cfg,name):
        self.name=name
        if name=='square':
            self.m,self.b,self.wall,dims=spherebox(0,6,True)
            self.f0=1.5*np.hypot(1/dims[0],1/dims[2])
            self.L=np.full((2,12),3+1j*d.T0*self.f0/3)
            self.L[:,d.active]+=47.
            self.L[1,0]+=100j
        else:
            self.m,self.b,self.wall=d.structure(cfg['g'],*d.levels['coarse'][:2],width=d.levels['coarse'][2])
            self.L=d.loads(cfg,3.)
            self.f0=3.
        self.k=2*np.pi*self.f0/3
        self.M=rwg.mass(self.m)
        self.Ms=csr_matrix(self.M)
        self.Ba=self.b[:,d.active]
        self.ell=self.L[0]
        self.n=len(self.b)
        self.cache={}
        self.count=0
        self.seed=None
    def metal(self,t):
        return rwg.impedance(self.m,self.k*(1+t))+d.RS*self.M
    def op(self,t,co=None):
        C=self.coeff if co is None else co
        return eval_series(C,t)+(self.b*resistance(self.ell,t))@self.b.T
    def dop(self,t):
        return eval_series(self.coeff,t,True)+(self.b*resdiff(self.ell,t))@self.b.T
    def prep(self):
        xi=np.cos(np.arange(11)*np.pi/10)
        self.coeff=np.empty((len(xi),self.n,self.n),complex)
        for i,x in enumerate(xi):self.coeff[i]=self.metal(x*WIDTH)
        self.lower=np.empty((len(xi)-2,self.n,self.n),complex)
        A=la.inv(cheb.chebvander(xi,10))
        B=la.inv(cheb.chebvander(xi[1:-1],8))
        # Transform each short column panel in place; keep both polynomial orders.
        hi=self.coeff.reshape(len(xi),-1);lo=self.lower.reshape(len(xi)-2,-1)
        for offset in range(0,self.n**2,16384):
            take=slice(offset,offset+16384)
            src=hi[:,take].copy()
            lo[:,take]=B@src[1:-1]
            hi[:,take]=A@src
        del src,lo,hi
        def ports(z):return np.eye(4)-100*self.Ba.T@la.solve(z,self.Ba)
        checks=[]
        for t in (-.10,.0127,.10):
            Z=self.metal(t)+(self.b*resistance(self.ell,t))@self.b.T
            interp=self.op(t)
            checks.append(dict(rel_f=t,Z=rel(interp,Z),S=rel(ports(interp),ports(Z))))
        self.checks=checks
        print('interpolation',self.name,checks,flush=True)
    def poles(self):
        # Local nonlinear eigensolve from a linearized shift-and-invert pencil.
        A=self.op(0);D=self.dop(0);lu=la.lu_factor(A)
        F=LinearOperator(A.shape,lambda x:la.lu_solve(lu,D@x),dtype=complex)
        raw,vec=eigs(F,k=12,which='LM',tol=1e-10,v0=np.random.default_rng(6123).normal(size=self.n))
        rows=[];seen=[];vectors=[]
        for seed,h in enumerate(raw):
            t=-1/h;v=vec[:,seed]
            if abs(t)>.135:continue
            for j in range(12):
                A=self.op(t);D=self.dop(t)
                border=np.block([[A,(D@v)[:,None]],[v.conj()[None,:],np.zeros((1,1))]])
                delta=la.solve(border,np.r_[-A@v,0.])
                t+=delta[-1]
                v=v+delta[:-1];v/=la.norm(v)
                if abs(delta[-1])<1e-12 or abs(t)>.15:break
            if not 0<t.imag or abs(t)>.115 or any(abs(t-f)<1e-7 for f in seen):continue
            seen.append(t);vectors.append(v)
            A=self.op(t);D=self.dop(t)
            residual=la.norm(A@v)/la.norm(D@v)
            slope=v@D@v
            stable=abs(v@self.op(t,self.lower)@v/slope)
            peak=100*la.norm(self.Ba.T@v)**2/(abs(slope)*t.imag)
            rows.append(dict(arm=self.name,index=len(vectors)-1,seed=seed,frequency=self.f0*(1+t.real),
                imag_GHz=self.f0*t.imag,loaded_Q=(1+t.real)/(2*t.imag),
                residual=residual,change9=stable,peak=peak,
                accepted=int(residual<1e-8 and stable<.01*t.imag and peak>1e-3)))
        np.savez_compressed(DATA/f'{self.name}_poles.npz',poles=np.array(seen),currents=vectors)
        rows.sort(key=lambda r:-r['peak'])
        table(f'{self.name}_poles.csv',rows)
        print('poles',self.name,len(rows),rows[:2],flush=True)
        return rows
    def eigensystem(self,axis,t):
        self.count+=1
        if axis=='frequency':
            A=self.op(t)
        else:
            z=(1-t)*self.L[0]+t*self.L[1]
            A=eval_series(self.coeff,0.)+(self.b*z)@self.b.T
        lam,V=la.eigh(A.imag,A.real,driver='gvd')
        return lam,V,A
    def tracks(self):
        l,V,A=self.eigensystem('frequency',0.)
        p,h=d.grid(5)
        F=rwg.field(self.m,self.k,p).reshape(-1,self.n)*h**1.5
        metric=la.norm(F@V,axis=0)*la.norm(V.T@self.b,axis=1)/np.hypot(1,l)
        order=np.argsort(-metric)[:6]
        s0=V[:,order]
        s0=s0*np.sign(s0[np.argmax(abs(s0),axis=0),np.arange(6)])
        output=[]
        def state(axis,t,prev=None,depth=0):
            if prev is None:
                z=A; allv=V;laa=l;choose=order;q=s0;ov=np.ones(6)
                next_best=np.zeros(6);previous_gap=np.zeros(6);eigenchanges=np.zeros(6,dtype=int)
                subcorr=1.;ambiguity=np.zeros(6,dtype=int)
            else:
                laa,allv,z=self.eigensystem(axis,t)
                idx,corr,cross=match(prev['q'],allv,self.Ms)
                q=allv[:,idx]*np.sign(corr)
                choose=idx;ov=abs(corr)
                if min(ov)<.9 and depth<3:
                    mid=(t+prev['t'])/2
                    a=state(axis,mid,prev,depth+1)
                    return state(axis,t,a,depth+1)
                scores=abs(cross)
                scores[np.arange(6),idx]=0.
                next_best=scores.max(axis=1)
                previous_gap=laa[idx]-prev['lambda']
                eigenchanges=np.array(idx!=prev['idx'],int)
                ambiguity=((ov<.90)|(next_best>.9*ov)).astype(int)
                # Normalize the two tracked subspaces in one geometry mass metric.
                q0=prev['q']
                c0=la.cholesky(q0.T@(self.Ms@q0));c1=la.cholesky(q.T@(self.Ms@q))
                joint=la.inv(c0).T@(q0.T@(self.Ms@q))@la.inv(c1)
                subcorr=la.svdvals(joint)[-1]
            gaps=np.minimum(np.r_[np.inf,np.diff(laa)],np.r_[np.diff(laa),np.inf])[choose]
            res=la.norm(z.imag@q-(z.real@q)*laa[choose],axis=0)/np.maximum(1.,la.norm(z.real@q,axis=0))
            item={'t':t,'q':q,'idx':choose,'lambda':laa[choose],'overlap':ov,
                  'runnerup':next_best,'shift':previous_gap,'ordinal_change':eigenchanges,
                  'cluster_gap':gaps,'residual':res,'ambiguous':ambiguity,
                  'subspace_cos':subcorr,'axis':axis,'depth':depth}
            output.append(item)
            return item
        center=state('frequency',0.)
        for direction in [-1,1]:
            prev=center
            for t in direction*np.arange(1,21)*.005:prev=state('frequency',t,prev)
        prev=state('loading',0.)
        for t in np.linspace(0,1,21)[1:]:prev=state('loading',t,prev)
        rows=[];data={'M':self.M,'seed_indices':order,'feed':self.b,'code01':self.L[:2]}
        for axis in ['frequency','loading']:
            points=sorted((o for o in output if o['axis']==axis),key=lambda u:u['t'])
            for key in points[0]:
                if key!='axis':data[f'{axis}_{key}']=np.array([o[key] for o in points])
            for x in points:
                for j in range(6):
                    val={key:a[j] for key,a in x.items() if key not in ('axis','q','t','depth','subspace_cos')}
                    rows.append(dict(axis=axis,param=x['t'],branch=j+1,depth=x['depth'],
                                     min_subspace_cos=x['subspace_cos'],**val))
        table(f'{self.name}_trajectory.csv',rows)
        np.savez_compressed(DATA/f'{self.name}_trajectory.npz',**data)
        summary={}
        for axis in ('frequency','loading'):
            subset=[r for r in rows if r['axis']==axis and r['param']!=0]
            summary[axis]=dict(samples=1+len(subset)//6,min_overlap=min(x['overlap'] for x in subset),
                    min_subspace_cos=min(r['min_subspace_cos'] for r in subset),
                    flagged=sum(int(r['ambiguous']) for r in subset),
                    index_flips=sum(int(r['ordinal_change']) for r in subset),
                    min_gap=min(r['cluster_gap'] for r in subset),
                    max_residual=max(r['residual'] for r in subset))
        print('trajectory',self.name,summary,flush=True)
        return summary

def run(cfg,name):
    t=now();kernel_ready()
    obj=Study(cfg,name)
    obj.prep()
    poles=obj.poles()
    stats={} if name=='square' else obj.tracks()
    save(name+'_trajectory.json',dict(arm=name,f0=obj.f0,M=obj.n,level='coarse' if name!='square' else 'n6/s10/w2',
       minX=obj.ell.imag.min(),fits=obj.checks,poles=len(poles),accepted=int(sum(v['accepted'] for v in poles)),
       eigensolves=obj.count,trace=stats,**cost(t)))
if __name__=='__main__':
    name=sys.argv[1] if len(sys.argv)>1 else 'original'
    cfg=d.baseline() if name in ['original','square'] else json.loads(Path(sys.argv[2]).read_text())
    run(cfg,name)
