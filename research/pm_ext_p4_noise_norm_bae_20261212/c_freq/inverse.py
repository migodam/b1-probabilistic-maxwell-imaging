"""Nonlinear batched reciprocal B/C wave fits and fixed-curvature controls."""
from freq_paths import METHODS, BANDS
from branch_history import F, np
from branch_model import _congruence, matrix_basis, noise_variance
from calibration import _embed, _board_blocks
from simulate import SIGMA, HOLD, external_loads
from bench import STATES
from scipy.sparse import block_diag, diags, eye, kron
from scipy.sparse.linalg import spsolve

I = np.arange(len(F))
PHI_SD = np.deg2rad(2.0)

def real(z):
    return np.concatenate((z.real, z.imag),axis=-1)

def vec(a,b):
    return np.matmul(a,b[...,None])[...,0]

def loss(sq,d,method):
    """Returns twice a cost and the IRLS weight, d cost / d squared norm."""
    if method == 'Huber':
        c = 1.5 * np.sqrt(d)
        r = np.sqrt(sq)
        return np.where(r <= c, sq, 2*c*r-c*c), np.minimum(1., c/np.maximum(r,1.e-22))
    if method == 'Student':
        return (4+d)*np.log1p(sq/4), (4+d)/(4+sq)
    if method.startswith('p'):
        p = float(method[1:])
        u = (1 + sq/d)/2
        return 4*d/p * (u**(p/2)-.5**(p/2)), u**(p/2-1)
    return sq,np.ones_like(sq)

class Fit:
    def __init__(self, front, raw, method):
        self.n = n = raw.shape[-1]
        self.a, self.k, self.q = (front[key] for key in ('a','k','q'))
        self.known = front['known']
        self.blocks = _board_blocks(front['board'],n)
        self.e, self.upper = matrix_basis(n)
        self.d = d = 2*len(self.e)
        self.method = method
        self.phase = method == 'Phase'
        self.observed = raw[-2:].transpose(1,0,2,3).copy()
        # Precomputed A/B roots, their C predictions, and per-root witness
        # covariances depend on the five anchors and B alone.
        def witness(g):
            e = front['mean'] - real(g[:,*self.upper])[:,None,:]
            s = np.sum(vec(front['factor'], e)**2,axis=-1)
            return np.where(front['valid'], s, np.inf)
        self.shift = 0
        absent = np.zeros(len(F),bool)
        if method == 'Register':
            offsets = np.array([0,-1,1])
            vals = [np.median(np.min(witness(np.roll(self.observed[:,1],r,axis=0)),axis=-1)[1:-1])
                    for r in offsets]
            self.shift = int(offsets[np.argmin(vals)])
            self.observed[:,1] = np.roll(self.observed[:,1],self.shift,axis=0)
            absent = ((I-self.shift)<0) | ((I-self.shift)>=len(F))
        self.pick = witness(self.observed[:,1]).argmin(axis=1)
        self.pick[absent] = 0
        self.x0 = real(front['roots'][I,self.pick][:,*self.upper])
        if self.phase:
            self.x0 = np.column_stack([self.x0,np.zeros(len(I))])
        if method == 'thermal':
            self.W = np.broadcast_to(np.diag(noise_variance(n,SIGMA,2)**(-.5)),(len(I),2*d,2*d))
        else:
            self.W = front['W'][I,self.pick].copy()
            self.W[absent,d:] = 0.

    def unpack(self,x):
        h = self.d//2
        return np.einsum('fm,mij->fij',x[:,:h]+1j*x[:,h:2*h],self.e)

    def forward(self,x,i=I,jac=True):
        d = self.d
        u = self.unpack(x)
        blocks = tuple(b[i] for b in self.blocks)
        y,tr = _embed(blocks,u[:,None],derivative=True)
        delta = y[:,1:] - y[:,:1]
        k = self.k[i,None]
        kt = k.swapaxes(-1,-2)
        left = np.linalg.solve(self.q[i,None]+delta, kt).swapaxes(-1,-2)
        wave = self.a[i,None] + left @ kt
        measured = self.observed[i].copy()
        if self.phase:
            measured[:,1] *= np.exp(-1j*x[:,-1,None,None])
        v = real((wave-measured)[...,*self.upper]).reshape(len(i),-1)
        whiten = self.W[i]
        r = vec(whiten,v)
        costs, weights = loss((r.reshape(len(i),2,d)**2).sum(axis=-1),d,self.method)
        obj = costs.sum(axis=-1)
        if self.phase:
            obj += (x[:,-1]/PHI_SD)**2
        if not jac:
            return obj
        deriv = _congruence(left@tr[:,:1],self.e,self.upper)-_congruence(left@tr[:,1:],self.e,self.upper)
        J = np.concatenate((np.concatenate((deriv.real,-deriv.imag),axis=-1),
                            np.concatenate((deriv.imag,deriv.real),axis=-1)),axis=-2).reshape(len(i),-1,d)
        if self.phase:
            phase_j = np.zeros((len(i),2*d,1))
            phase_j[:,d:,0] = real((1j*measured[:,1])[...,*self.upper])
            J = np.concatenate((J,phase_j),axis=-1)
        J = whiten @ J
        return obj,r,J,weights

    def predict_x(self,u):
        base = tuple(b[:,0] for b in self.blocks)
        y0 = _embed(base,u)
        preds = []
        for name,added in external_loads(F,self.n).items():
            eff = _embed(base,u+added)-y0+self.known[:,STATES.index(HOLD[name])]
            preds.append(self.a+self.k@np.linalg.solve(self.q+eff,self.k.swapaxes(-1,-2)))
        return np.stack(preds)

    def local(self):
        x = self.x0.copy()
        # 0 at cap, 1 accepted update tolerance, 2 failed passive descent.
        status = np.zeros(len(I),int)
        counts = np.zeros(len(I),int)
        active = I
        for step in range(16):
            if not len(active):
                break
            counts[active] += 1
            at = x[active]
            old,r,J,w = self.forward(at,active)
            JT = J.swapaxes(-1,-2)*np.repeat(w,self.d,axis=1)[:,None,:]
            H = JT@J + 1e-8*np.eye(J.shape[-1])
            g = vec(JT,r)
            if self.phase:
                H[:,-1,-1] += PHI_SD**(-2)
                g[:,-1] += at[:,-1]/PHI_SD**2
            stepdir = np.linalg.solve(H,-g[...,None])[...,0]
            waiting = np.arange(len(active))
            for half in range(8):
                where = active[waiting]
                inc = stepdir[waiting]*.5**half
                cand = at[waiting]+inc
                score = self.forward(cand,where,jac=False)
                feasible = np.linalg.eigvalsh(self.unpack(cand).real)[:,0] > 0.
                accept = feasible & (score <= old[waiting] + 1e-11)
                x[where[accept]] = cand[accept]
                close = np.linalg.norm(inc,axis=1) <= 1e-8*np.maximum(1.,np.linalg.norm(cand,axis=1))
                status[where[accept&close]] = 1
                waiting = waiting[~accept]
                if not len(waiting):
                    break
            status[active[waiting]] = 2
            active = np.flatnonzero(status==0)
        obj,r,J,w = self.forward(x)
        return x, status, counts, obj, w

    def band(self,init,max_steps=8,tail_prior=False):
        assert not self.phase
        count,d = len(I),self.d
        x = init.copy()
        D = diags([np.ones(count-2),-2*np.ones(count-2),np.ones(count-2)],(0,1,2),
                  shape=(count-2,count),format='csc')
        R = kron(D,eye(d),format='csc')/.0006
        def prior(x):
            s = (R@x.ravel()).reshape(count-2,d)
            f,w = loss((s*s).sum(axis=1),d,'Student' if self.method=='curvature_t' or tail_prior else 'GLS')
            return f.sum(),w
        status = 0
        for step in range(max_steps):
            obj,r,J,w = self.forward(x)
            penalty,rw = prior(x)
            cost = obj.sum()+penalty
            JT = J.swapaxes(-1,-2)*np.repeat(w,d,axis=1)[:,None,:]
            A = block_diag(JT@J,format='csc')
            P = R.T@diags(np.repeat(rw,d),format='csc')@R
            g = vec(JT,r).ravel()+P@x.ravel()
            update = spsolve(A+P+1e-8*eye(x.size),-g).reshape(x.shape)
            for half in range(8):
                cand = x+update*.5**half
                score = self.forward(cand,jac=False).sum()+prior(cand)[0]
                if score <= cost and np.linalg.eigvalsh(self.unpack(cand).real).min()>0:
                    x = cand
                    break
            else:
                status = 2
                break
            if np.linalg.norm(update*.5**half)<=1e-7*max(1.,np.linalg.norm(x)):
                status = 1
                break
        obj,r,J,w = self.forward(x)
        return x, np.array([status]), np.array([step+1]), obj, w
