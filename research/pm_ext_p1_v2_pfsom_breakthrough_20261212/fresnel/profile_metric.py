"""Restricted unit-displacement cost of the original, weighted full-wave tangent.

No shape inputs.  The candidate inherits FresnelDBIM's actual acceptance loop.
"""
from time import perf_counter
import numpy as np
from fresnel_dbim import FresnelDBIM, _host, _sync, contrast_at


def pieces(xp, n, q):
    """Indices and coefficient of orthonormal indicator columns of q^3 subcubes."""
    assert n % q == 0 and n > q
    edge = n//q
    i = xp.arange(n)//edge
    ids = (i[:,None,None]*q*q+i[None,:,None]*q+i[None,None,:]).reshape(-1)
    return ids, edge**(-1.5)


def prior_parts(xp, n, q, ridge, smoothness):
    """diag(Q), QP for the ancestor's exact unpadded first differences."""
    idx,c = pieces(xp,n,q)
    P = xp.zeros((n**3,q**3),dtype=xp.float64)
    P[xp.arange(n**3),idx] = c
    b = P.reshape(n,n,n,-1)
    lap = xp.zeros_like(b)
    degree = xp.zeros((n,n,n),dtype=xp.float64)
    for axis in range(3):
        lo,hi = [slice(None)]*3,[slice(None)]*3
        lo[axis],hi[axis] = slice(None,-1),slice(1,None)
        lo,hi = tuple(lo),tuple(hi)
        diff = b[lo]-b[hi]
        lap[lo] += diff
        lap[hi] -= diff
        degree[lo] += 1
        degree[hi] += 1
    diag = (ridge+smoothness*degree.ravel())/n**3
    HP = (ridge*P + smoothness*lap.reshape(P.shape))/n**3
    return diag, HP, P, idx, c


def selected_rows(xp, tx, rx, ports, sl):
    """K_ij before the scalar rx_scale, the gain and the possible conjugation."""
    si,ri = ports._source_rows[sl],ports._receive_rows[sl]
    a = tx[si,0]*rx[ri,0]
    for j in range(1,3):
        a += tx[si,j]*rx[ri,j]
    return a.reshape(len(si),-1)


def update_parts(xp, diag, HP, tx, rx, ports, energy_scale, q, check):
    """Accumulate diag(K^T K), (K^T K)P for real inputs. Stream over measured rows."""
    n = ports.geometry.n
    e = n//q
    for i in range(0,len(ports.keys),256):
        check()
        Z = selected_rows(xp,tx,rx,ports,slice(i,i+256))
        # For real unknowns the Gram is Re(K^H K).  Gain phase and
        # conjugation cancel; scalar energy_scale carries the weighted magnitude.
        for t in (Z.real, Z.imag):
            D = xp.ascontiguousarray(t, dtype=xp.float64)
            coarse = D.reshape(len(D),q,e,q,e,q,e).sum(axis=(2,4,6)).reshape(len(D),-1)/e**1.5
            diag += energy_scale * (D*D).sum(axis=0)
            HP += energy_scale * (D.T@coarse)


def restricted_variance(xp, diag, HP, P, idx, c):
    """Exactly profile over span(P,e_i) using an SPD block inverse."""
    A = P.T@HP
    defect = float(xp.linalg.norm(A-A.T)/xp.linalg.norm(A))
    A = (A+A.T)*.5
    inv = xp.linalg.inv(A)
    R = HP@inv
    denom = diag-(R*HP).sum(axis=1)
    rd = float(xp.min(denom/diag))
    if not np.isfinite(rd) or rd<=0 or defect>1e-7:
        raise ArithmeticError("Ill-conditioned restricted Schur system")
    correction = 1-c*R[xp.arange(len(diag)),idx]
    v = c*c*xp.diag(inv)[idx] + correction**2/denom
    if not bool(xp.all(xp.isfinite(v))) or float(xp.min(v*diag))<1-1e-6:
        raise ArithmeticError("Invalid profiled displacement cost")
    return v, A, dict(min_relative_schur=rd,asymmetry=defect)


class Profile(FresnelDBIM):
    """Frozen physical profiles and quadratic majorizer, evaluated in contrast coordinates."""
    q = 6
    policy = "profile"
    def fit(self,keys,waveform,**kwargs):
        self.observed = np.asarray(waveform)
        self.variance = None
        self.extra = {}
        self.diagnostic = {}
        return super().fit(keys,waveform,**kwargs)

    def _fit_state(self,material,by_frequency,check_budget):
        states = super()._fit_state(material,by_frequency,check_budget)
        if self.variance is not None:
            return states
        xp = self.xp
        n,q = self.geometry.n,self.q
        _sync(xp)
        start = perf_counter()
        # Request the linearization that the original next LM step needs. Keep
        # it in WaveState; FresnelPorts.physical(cached=...) uses it without a
        # second transmission solve. The clock already includes this work.
        fit_energy,res_energy = 0.,0.
        for f,(pos,ports,cal) in by_frequency.items():
            check_budget()
            x = contrast_at(material,f)
            back = self.backend(f) if bool(xp.any(x)) else None
            states[f] = ports.physical(x,back,linearize=True,reciprocal=True,cached=states[f],
                                       state_tolerance=self.options.state_tolerance)
            y = self.observed[pos].astype(np.complex128)
            z = _host(xp,states[f].waveform).astype(np.complex128)
            z = cal.gain_pp*(z.conj() if cal.conjugate_model else z)
            fit_energy += cal.fit_weight**2 * np.vdot(y,y).real
            res_energy += cal.fit_weight**2 * np.vdot(z-y,z-y).real
        if not fit_energy>0 or not res_energy>0:
            raise ArithmeticError("Profile scale requires finite nonzero training energy and residual")
        _sync(xp)
        t0 = perf_counter()
        self.build(by_frequency,states,fit_energy,res_energy,check_budget)
        _sync(xp)
        self.diagnostic.update(initial_jacobian_s=t0-start, metric_s=perf_counter()-t0,
                               fit_energy=float(fit_energy),prefix_residual_energy=float(res_energy),
                               complex_rows=len(self.observed),block_width=self.q)
        return states

    def build(self,by_frequency,states,fit_energy,res_energy,check_budget):
        xp,n,q = self.xp,self.geometry.n,self.q
        diag,HP,P,idx,c = prior_parts(xp,n,q,self.options.ridge,self.options.smoothness)
        for f,(_,ports,cal) in by_frequency.items():
            scale = abs(complex(ports.rx_scale)*cal.gain_pp*cal.fit_weight)**2/fit_energy
            update_parts(xp,diag,HP,states[f].tx,states[f].rx,ports,scale,q,check_budget)
        v,A,diag_info = restricted_variance(xp,diag,HP,P,idx,c)
        eta2 = float(res_energy/(2*len(self.observed)*fit_energy))
        self.eta2 = eta2
        self.variance = (eta2*v).reshape((n,)*3).astype(self.rd)
        self.extra = dict(variance_unscaled=_host(xp,v), diagonal=_host(xp,diag),
                          restricted_gram=_host(xp,A), eta2=np.array(eta2))
        scale = np.sqrt(eta2*self.extra["variance_unscaled"])
        compensation = self.extra["variance_unscaled"]*self.extra["diagonal"]
        _sync(xp)
        self.diagnostic = dict(**diag_info, eta2=eta2,
                               threshold_quantiles=np.quantile(scale,[0,.1,.5,.9,1]).tolist(),
                               gain_quantiles=np.quantile(compensation,[0,.1,.5,.9,1]).tolist())

    def _prior_cost(self,material):
        z = material[0]
        penalty = .5*self.eta2*float(self.xp.log1p(z*z/self.variance).sum(dtype=self.xp.float64))
        return super()._prior_cost(material)+penalty

    def _prior_linearization(self,material):
        x = material[0]
        w = self.eta2/(self.variance+x*x)
        def apply(d):
            q = self._prior(d)
            q[0] += w*d[0]
            return q
        return apply(material),apply


def coarse_columns(xp,field,n,q):
    e=n//q
    return field.reshape(len(field),3,q,e,q,e,q,e).transpose(
        2,4,6,0,1,3,5,7).reshape(q**3,len(field),3*e**3)


def project_rows(xp,tx,rx,ports,n,q):
    T=coarse_columns(xp,tx.astype(xp.complex128,copy=False),n,q)
    R=coarse_columns(xp,rx.astype(xp.complex128,copy=False),n,q)
    pairs = R@T.transpose(0,2,1)
    return (n//q)**(-1.5)*ports.rx_scale*pairs[:,ports._receive_rows,ports._source_rows].T


def factor_split(xp,QP,A,B):
    # Q1 = C C^T. All dense inverses below are only q^3 by q^3.
    J = np.linalg.inv(np.linalg.cholesky(A))
    whitened = J@B@J.T
    d,U = np.linalg.eigh((whitened+whitened.T)*.5)
    if not np.isfinite(d).all() or d.min() < -1.e-9*max(1.,d.max()):
        raise ArithmeticError("Projected tangent Gram is not positive semidefinite")
    d=np.maximum(d,0.)
    factor=J.T@(U*np.sqrt(d/(1+d)))
    return QP@xp.asarray(factor),d


class Split(Profile):
    policy = "split"
    def build(self,by_frequency,states,fit_energy,res_energy,check_budget):
        xp,n,q = self.xp,self.geometry.n,self.q
        _,QP,P,idx,c=prior_parts(xp,n,q,self.options.ridge,self.options.smoothness)
        A=_host(xp,P.T@QP)
        B=xp.zeros(A.shape,dtype=xp.float64)
        probe=xp.sin(xp.arange(q**3,dtype=xp.float64)*.53)
        dx=(c*probe[idx]).reshape(n,n,n)
        err=0.
        for f,(_,ports,inst) in by_frequency.items():
            check_budget()
            tx,rx = states[f].tx,states[f].rx
            K=project_rows(xp,tx,rx,ports,n,q)
            ref=ports.jv(tx,rx,dx.astype(self.rd))
            err=max(err,float(xp.linalg.norm(K@probe-ref)/xp.linalg.norm(ref)))
            self.calls["jacobian_products"]+=1
            B += (abs(inst.gain_pp*inst.fit_weight)**2/fit_energy)*(K.conj().T@K).real
        if err>1.e-4:
            raise ArithmeticError("Block field pairing inconsistent with physical Jv")
        B=_host(xp,B)
        self.columns,lam=factor_split(xp,QP,A,B)
        self.variance=True
        self.extra=dict(prior_restricted=A,data_restricted=B,whitened_eigenvalues=lam)
        gain=float((lam/(1+lam)).sum())
        self.diagnostic=dict(projected_tangent_relative=err,relative_trace=gain/n**3,
            block_relative_trace=gain/q**3,unit_crossing=int(np.sum(lam>1)),
            whitened_extrema=[float(lam[0]),float(lam[-1])],policy=self.policy)
        self.trace_fraction=gain/n**3

    def _u(self,v):
        a=self.columns.T@v[0].ravel()
        ret=self.xp.zeros_like(v)
        ret[0]=(self.columns@a).reshape(v[0].shape)
        return ret

    def _sectors(self,v,w):
        # R = x^T B0 x + p^T B1 p. Return B0*v, B1*w.
        if self.policy=="split":
            return self._prior(v)-self._u(v),self._u(w)
        if self.policy=="flip":
            return self._u(v),self._prior(w)-self._u(w)
        if self.policy=="isotropic":
            a=self.trace_fraction
            return (1-a)*self._prior(v), a*self._prior(w)
        raise ValueError(self.policy)

    def _prior_cost(self,material):
        x=material.astype(self.xp.float64)
        p=x/(1+x/3)
        a,b=self._sectors(x,p)
        return .5*float(self.xp.vdot(x,a)+self.xp.vdot(p,b))

    def _prior_linearization(self,material):
        x=material.astype(self.xp.float64)
        p=x/(1+x/3)
        dp=1/(1+x/3)**2
        def apply(direction):
            d=direction.astype(self.xp.float64)
            a,b=self._sectors(d,dp*d)
            return (a+dp*b).astype(self.rd)
        a,b=self._sectors(x,p)
        return (a+dp*b).astype(self.rd),apply


class Flip(Split):
    policy="flip"


class Isotropic(Split):
    policy="isotropic"


def dct_prior(n,q,ridge,smoothness):
    """Neumann Q spectrum and exact diagonal/edge variances of Q^{-1}."""
    i = np.arange(n)
    D = np.sqrt(2./n)*np.cos(np.pi*(i[:,None]+.5)*i[None,:]/n)
    D[:,0] = 1./np.sqrt(n)
    z = 4*np.sin(np.pi*i/(2*n))**2
    lam = (ridge+smoothness*(z[:,None,None]+z[None,:,None]+z[None,None,:]))/n**3
    variances = []
    for k in range(4):
        basis = [D**2,D**2,D**2]
        if k:
            basis[k-1] = np.diff(D,axis=0)**2
        variances.append(np.einsum("ijk,ai,bj,ck->abc",1/lam,*basis,optimize=True))
    return np.ascontiguousarray(D[:,:q]),lam[:q,:q,:q].ravel(),variances


def dct_rows(Z,D):
    """Separable KP for rows of K in row-major voxel order."""
    n,q=D.shape
    m=len(Z)
    a=Z.reshape(-1,n)@D
    b=a.reshape(m,n,n,q).transpose(0,1,3,2).reshape(-1,n)@D
    c=b.reshape(m,n,q,q).transpose(0,3,2,1).reshape(-1,n)@D
    return c.reshape(m,q,q,q).transpose(0,3,1,2).reshape(m,-1)


def material_basis(xp,D):
    return xp.kron(xp.kron(D,D),D)


def variance_gates(xp,P,lam,B,v0,eta2):
    """Exact precision increment of the restricted K P P^T likelihood."""
    h = 1/np.sqrt(lam)
    core = (h[:,None]*B)*h[None,:]
    d,U = np.linalg.eigh((core+core.T)*.5)
    if not np.isfinite(d).all() or d.min() < -1.e-9*max(1.,d.max()):
        raise ArithmeticError("DCT projection lost positive semidefiniteness")
    d=np.maximum(d,0.)
    n=v0[0].shape[0]
    C=(P@xp.asarray(h[:,None]*U*np.sqrt(d/(1+d)))).reshape(n,n,n,-1)
    gates=[]
    smallest=1.
    for j,V0 in enumerate(v0):
        z = C if j==0 else xp.diff(C,axis=j-1)
        removed = (z*z).sum(axis=-1)
        V=xp.asarray(V0)
        ratio = float(xp.min((V-removed)/V))
        smallest=min(ratio,smallest)
        if not ratio>0:
            raise ArithmeticError("Nonpositive gated variance")
        gates.append(removed/(V*(V-removed)*eta2))
    return gates,d,smallest


class Edge(Profile):
    """A frozen physical gate on each original first-difference and amplitude row."""
    policy="edge"

    def build(self,by_frequency,states,fit_energy,res_energy,check_budget):
        xp,n,q=self.xp,self.geometry.n,self.q
        D,lam,V=dct_prior(n,q,self.options.ridge,self.options.smoothness)
        T=xp.asarray(D,dtype=xp.complex128)
        P=material_basis(xp,xp.asarray(D))
        probe=xp.sin(.57*xp.arange(q**3,dtype=xp.float64))
        dx=(P@probe).reshape((n,)*3)
        B=xp.zeros((q**3,q**3),dtype=xp.float64)
        err=0.
        for f,(_,ports,inst) in by_frequency.items():
            check_budget()
            tx,rx=states[f].tx,states[f].rx
            rows=[]
            for j in range(0,len(ports.keys),160):
                Z=selected_rows(xp,tx,rx,ports,slice(j,j+160))
                rows.append(dct_rows(Z.astype(xp.complex128),T))
            K=ports.rx_scale*xp.concatenate(rows)
            ref=ports.jv(tx,rx,dx.astype(self.rd))
            self.calls["jacobian_products"]+=1
            err=max(err,float(xp.linalg.norm(K@probe-ref)/xp.linalg.norm(ref)))
            B += (abs(inst.gain_pp*inst.fit_weight)**2/fit_energy)*(K.conj().T@K).real
        if err>1.e-4:
            raise ArithmeticError("DCT field pairing inconsistent with physical Jv")
        self.eta2=float(res_energy/(2*len(self.observed)*fit_energy))
        B=_host(xp,B)
        self.gates,d,smallest=variance_gates(xp,P,lam,B,V,self.eta2)
        if self.policy=="avg":
            a=self.gates[0].mean()
            e=sum(g.sum() for g in self.gates[1:])/sum(g.size for g in self.gates[1:])
            self.gates=[xp.ones_like(g)*(e if j else a) for j,g in enumerate(self.gates)]
        self.variance=True
        self.extra=dict(eta2=np.array(self.eta2),prior_eigenvalues=lam,
                        data_restricted=B,whitened_eigenvalues=d)
        for j,g in enumerate(self.gates):
            self.extra["gate_"+str(j)]=_host(xp,g)
        all_edges=np.concatenate([self.extra[f"gate_{j}"].ravel() for j in (1,2,3)])
        self.diagnostic=dict(policy=self.policy,projected_tangent_relative=err,
                eta2=self.eta2,min_variance_ratio=smallest,
                component_gate_quantiles=np.quantile(self.extra["gate_0"],[0,.1,.5,.9,1]).tolist(),
                edge_gate_quantiles=np.quantile(all_edges,[0,.1,.5,.9,1]).tolist(),
                relative_trace=float((d/(1+d)).sum()/n**3),unit_crossing=int(np.sum(d>1)))

    def _components(self,z):
        return [z]+[self.xp.diff(z,axis=i) for i in range(3)]

    def _scales(self):
        n = self.geometry.n
        return [self.options.ridge/n**3]+[self.options.smoothness/n**3]*3

    def _prior_cost(self,material):
        xp=self.xp
        total=0.
        for a,g,c in zip(self._components(material[0].astype(xp.float64)),self.gates,self._scales()):
            t=a*a
            if self.policy in ("edge","avg"):
                u=xp.log1p(g*t)/xp.where(g>0,g,1.)
                val=xp.where(g>0,u,t)
            elif self.policy=="root":
                val=2*t/(1+xp.sqrt(1+g*t))
            else:
                raise ValueError(self.policy)
            total+=c*val.sum()
        return .5*float(total)

    def _prior_linearization(self,material):
        xp=self.xp
        weights=[]
        for a,g,c in zip(self._components(material[0].astype(xp.float64)),self.gates,self._scales()):
            b=1+g*a*a
            weights.append((c/(b if self.policy in ("edge","avg") else xp.sqrt(b))).astype(self.rd))
        def apply(d):
            v=xp.zeros_like(d)
            y=v[0]
            y[...] = weights[0]*d[0]
            for axis in range(3):
                lo,hi=[slice(None)]*3,[slice(None)]*3
                lo[axis],hi[axis]=slice(None,-1),slice(1,None)
                lo,hi=tuple(lo),tuple(hi)
                diff=(d[0][hi]-d[0][lo])*weights[axis+1]
                y[lo]-=diff
                y[hi]+=diff
            return v
        return apply(material),apply


class Root(Edge):
    policy="root"


class Average(Edge):
    policy="avg"
