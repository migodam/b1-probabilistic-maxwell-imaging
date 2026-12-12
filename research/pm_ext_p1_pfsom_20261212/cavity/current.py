"""Current-domain updates. Neither truth nor held-out data is an input."""
from common import (np, linalg, sym, normsq, load, load_transfer, passive_indices, upper, vscale,
                    effective_waves, solve_current, z_to_s, RTOL, LIMIT, MAX_N, perf_counter)
from inverse import _material_problem


def read_material(J,E,regularizer_gram):
    """Bound-constrained quadratic minimization by a primal-dual active set."""
    n = len(J)//3
    b = (J.conj()*E).real.reshape(n,-1).sum(axis=1)
    p = (E.real**2+E.imag**2).reshape(n,-1).sum(axis=1)
    H = regularizer_gram.copy()
    H.flat[::n+1] += p
    x = linalg.solve(H,b,assume_a='pos',check_finite=False)
    for _ in range(30):
        z = x - (H@x-b)/H.diagonal()
        if np.max(np.abs(x-np.clip(z,0.,4.))) < 1.e-10:
            return np.clip(x,0.,4.)
        free = (z>0)&(z<4)
        x = np.where(z>=4.,4.,0.)
        if free.any():
            x[free] = linalg.solve(H[np.ix_(free,free)],(b-H@x)[free],assume_a='pos',check_finite=False)
    raise ArithmeticError('box KKT equations failed')


def gain_and_basis(L, threshold=RTOL):
    u,s,vh = linalg.svd(L,full_matrices=False,check_finite=False)
    r = int(np.count_nonzero(s>=s[0]*threshold))
    return u[:,:r].conj().T/s[:r,None], vh[:r].conj().T, s


def loaded_derivative(CQ,W):
    """triu(W^T sym(C Q a) W); C-order vectorization of a."""
    l = W.transpose(0,2,1)@CQ             # k,4,q
    w = W.transpose(0,2,1)                # k,4,12
    i,j = np.triu_indices(l.shape[1])
    t = l[:,i,:,None]*w[:,j,None,:]+l[:,j,:,None]*w[:,i,None,:]
    return .5*t.reshape(len(l)*len(i),-1)


def dots(a,b,independent):
    if independent:
        return (a.conj()*b).real.sum(axis=0)
    return float(np.vdot(a,b).real)


def pr_direction(g,history,independent):
    d = -g
    if history is not None:
        before,d0 = history
        beta = dots(g,g-before,independent)/np.maximum(dots(before,before,independent),1.e-300)
        d += np.maximum(0.,beta)*d0
        d = np.where(dots(g,d,independent)>=0,-g,d)
    return d


class PF:
    independent = False
    def __init__(self,x,S0,B,C,G,Q,A,gamma,y,Aonly=False):
        self.S0,self.B,self.C,self.G,self.Q = S0,B,C,G,Q
        self.Qh = Q.conj().T
        self.J = solve_current(B,G,x)
        self.A,self.gamma,self.y = A,gamma,y
        self.size = (len(A) if Aonly else Q.shape[1])*len(C)
        self.CQ = C@Q
        self.ratio = None
        self.ranks = []
        self.gains = []
        self.lock_leaks = []

    def refresh(self):
        # Keep the weak linearized data term even for PF-A.
        S = self.S0 + sym(self.C@self.J)
        W = load_transfer(S,self.A,self.gamma)
        r0 = upper(S[self.A]@W-self.y).ravel()
        L = loaded_derivative(self.CQ,W)
        if self.ratio is None:
            self.ratio = len(L)/normsq(L)
        left,V,s = gain_and_basis(L[:,:self.size])
        self.ranks.append(V.shape[1])
        self.gains.append(s)
        self.V = np.pad(V,((0,L.shape[1]-self.size),(0,0)))
        self.Vh = self.V.conj().T
        a = -self.V@(left@r0)
        self.J += self.Q@a.reshape(self.CQ.shape[1],-1)
        self.linear_r = r0+L@a
        self.L = L
        self.Lh = L.conj().T

    def project(self,g):
        b = (self.Qh@g).ravel()
        return g-self.Q@(self.V@(self.Vh@b)).reshape(self.CQ.shape[1],-1)

    def direction(self,g,hist):
        h = g+self.ratio*self.Q@(self.Lh@self.linear_r).reshape(self.CQ.shape[1],-1)
        gc = self.project(h)
        d = pr_direction(gc,hist,False)
        b = (self.Qh@d).ravel()
        self.lock_leaks.append(float(np.linalg.norm(self.Vh@b)/max(np.linalg.norm(d),1.e-30)))
        return d,self.L@b,(gc,d)

    def predict(self):
        return load(self.S0+sym(self.C@self.J),self.A,self.gamma)[0]

    def propagate(self,j):
        return self.G@j

    def adjoint(self,r):
        # G is complex symmetric in both working fixtures.
        return (self.G@r.conj()).conj()


def low_fourier(n):
    pos = np.indices((n,)*3).reshape(3,-1).T
    freq = np.indices((3,)*3).reshape(3,-1)-1
    F = np.exp((2j*np.pi/n)*(pos@freq))/n**1.5
    return np.kron(F,np.eye(3))


class Coded:
    """Classical affine SOM/FFT-TSOM adapted to each loaded code and observed source mask."""
    independent = True
    def __init__(self,x,S0,B,C,G,A,gamma,y,tsom=False):
        self.b,self.G,self.C = B,G,C
        y0 = load(S0,A,gamma)[0]
        self.y0 = y0
        W = load_transfer(S0,A,gamma)
        P = passive_indices(len(S0),A)
        p = len(P)
        g = np.eye(p)*gamma[:,None,:]
        self.T = np.linalg.solve(np.eye(p)-g@S0[np.ix_(P,P)],g)
        self.Bp = B[:,P]
        self.Cp = C[P]
        self.k,self.a = len(gamma),len(A)
        self.B = (B@W).transpose(1,0,2).reshape(len(B),-1)
        self.rx = W.transpose(0,2,1)@C
        self.obs = np.zeros((self.k*self.a,self.a,len(B)),complex)
        data = np.zeros((self.a,self.k*self.a),complex)
        self.Vh = np.zeros_like(self.obs)
        D = np.zeros_like(self.B)
        rank = 0
        self.gains = []
        for k in range(self.k):
            for j in range(self.a):
                col = k*self.a+j
                rows = slice(None,j+1)
                L = self.rx[k,rows]
                r = (y[k,rows,j]-y0[k,rows,j])
                self.obs[col,rows] = L
                data[rows,col] = r
                left,V,s = gain_and_basis(L)
                rank += V.shape[1]
                self.gains.append(np.pad(s,(0,self.a-len(s))))
                self.Vh[col,:V.shape[1]] = V.conj().T
                D[:,col] = V@(left@r)
        self.V = self.Vh.transpose(0,2,1).conj()
        self.obs_h = self.obs.transpose(0,2,1).conj()
        self.ratio = sum((i+1)*self.k for i in range(self.a))/normsq(self.obs)
        self.F = low_fourier(round(len(x)**(1/3))) if tsom else None
        J0 = solve_current(B,G,x)
        W0 = load_transfer(S0+C@J0,A,gamma)
        j0 = (J0@W0).transpose(1,0,2).reshape(len(B),-1)
        if tsom:
            j0 = self.F@(self.F.conj().T@j0)
        self.J = D + self.project(j0)
        self.linear_r = self.observe(self.J)-data
        self.ranks = [rank]
        self.lock_leaks = []

    def project(self,h):
        z = self.Vh@h.T[:,:,None]
        return h-(self.V@z).squeeze(-1).T

    def observe(self,d):
        return (self.obs@d.T[:,:,None]).squeeze(-1).T

    def direction(self,g,hist):
        h = g+self.ratio*(self.obs_h@self.linear_r.T[:,:,None]).squeeze(-1).T
        gc = self.project(h)
        if self.F is not None:
            gc = self.F.conj().T@gc
        dc = pr_direction(gc,hist,True)
        d = dc if self.F is None else self.project(self.F@dc)
        self.lock_leaks.append(float(np.linalg.norm(self.Vh@d.T[:,:,None])/max(np.linalg.norm(d),1.e-30)))
        return d,self.observe(d),(gc,dc)

    def predict(self):
        return self.y0+self.rx@self.J.reshape(len(self.J),self.k,self.a).transpose(1,0,2)

    def propagate(self,j):
        r = (self.Cp@j).reshape(len(self.Cp),self.k,self.a).transpose(1,0,2)
        return self.G@j+self.Bp@(self.T@r).transpose(1,0,2).reshape(len(self.Cp),-1)

    def adjoint(self,r):
        return self.propagate(r.conj()).conj()


def iterate(o,x,regularizer_gram,history):
    E = o.B+o.propagate(o.J)
    xx = vscale(x)
    r = o.J-xx*E
    g = r-o.adjoint(xx*r)
    d,ld,hist = o.direction(g,history)
    gd = o.propagate(d)
    ad = d-xx*gd
    num = dots(r,ad,o.independent)+o.ratio*dots(o.linear_r,ld,o.independent)
    den = dots(ad,ad,o.independent)+o.ratio*dots(ld,ld,o.independent)
    alpha = -num/np.maximum(den,1.e-300)
    o.J += alpha*d
    o.linear_r += alpha*ld
    E += alpha*gd
    x = read_material(o.J,E,regularizer_gram)
    return hist,x,normsq(o.J-vscale(x)*E)


def current_fit(model,A,gamma,y,sigma,method,nmax=MAX_N,limit=LIMIT):
    t = perf_counter()
    x0,_,_,_,R = _material_problem(model,.12,(0.,4.),.75,.55)
    x = x0.copy()
    trace,materials = [],[]
    best = {}
    stop = 'material evaluation limit'
    def audit(x,aux=None,state=None):
        S = z_to_s(model.forward(x)[0])[0]
        pred = load(S,A,gamma)[0]
        loss = normsq(upper(pred-y))/sigma**2
        cost = loss+normsq(R@x)
        elapsed = perf_counter()-t
        accepted = bool(elapsed<=limit and cost<best.get("objective",np.inf))
        trace.append(dict(elapsed=elapsed,data_sse=loss,objective_sse=cost,accepted=accepted,
                          state_sse=state,aux_data_sse=aux))
        materials.append(x.copy())
        if accepted:
            best.update(x=x.copy(),S=S,prediction=pred,data_sse=loss,objective=cost,step=len(trace)-1)
        return elapsed
    audit(x)
    S0,B,C,G,Q = effective_waves(model,A)
    ispf = method.startswith('pf')
    if ispf:
        o = PF(x,S0,B,C,G,Q,A,gamma,y,Aonly=method=='pf-a')
    else:
        o = Coded(x,S0,B,C,G,A,gamma,y,tsom=method=='tsom')
    for i in range(nmax-1):
        if perf_counter()-t>=limit:
            stop = 'wall-clock limit'
            break
        if i%4==0:
            history = None
            if ispf:
                o.refresh()
            H = (sigma*sigma*o.ratio)*(R.T@R)
        history,x,state = iterate(o,x,H,history)
        aux = normsq(upper(o.predict()-y))/sigma**2
        elapsed = audit(x,aux,state)
        if elapsed>limit:
            stop = 'wall-clock limit; last candidate excluded'
            break
    if 'x' not in best:
        raise RuntimeError('no eligible physical endpoint')
    result = {**best,'stop':stop,'seconds':perf_counter()-t,'nfev':len(trace),'trace':trace,
              'success':False,'in_budget':True,'prefix_fallback':'wall-clock' in stop}
    extras = dict(currents_last=o.J, x_trace=np.stack(materials), sv=np.stack(o.gains),
                  ranks=np.asarray(o.ranks), max_lock_leak=max(o.lock_leaks,default=0.),
                  tau2=sigma**2*o.ratio, selected_step=best['step'],
                  state_sse=np.array([r['state_sse'] for r in trace[1:]]),
                  aux_data_sse=np.array([r['aux_data_sse'] for r in trace[1:]]))
    return result,extras
