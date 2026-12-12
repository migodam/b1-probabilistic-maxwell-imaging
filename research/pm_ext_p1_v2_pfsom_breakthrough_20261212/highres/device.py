"""Colab FFT-VIE accelerator with original stencil, incidents, and terminal model.

CUDA changes the linear solver only. The capacitive self block is the exact
diagonal of the parent discrete operator. A complex128 original-equation audit
is required for every field column. A full dense pivoted LU is the safety net.
"""
from time import perf_counter

from common import np
from contract import FREQUENCIES, FIT_FREQS
from physics import Fixture

_AX = (-3, -2, -1)


def _dense(stencil, n, ids):
    """Return G_{ij} in component-major order on exact support, no threshold."""
    ii = np.array(np.unravel_index(ids, (n,)*3))
    dx, dy, dz = (ii[:, :, None] - ii[:, None, :]) % stencil.shape[-1]
    G = np.empty((3*len(ids), 3*len(ids)), dtype=stencil.dtype)
    blocks = G.reshape(3, len(ids), 3, len(ids))
    for c, (i,j) in enumerate(zip(*np.triu_indices(3))):
        blocks[i,:,j,:] = stencil[c, dx, dy, dz]
        if i != j:
            blocks[j,:,i,:] = blocks[i,:,j,:]
    return G


class CertifiedCPU(Fixture):
    """Parent solver, with exact restriction on failure for sparse references."""
    def direct_support(self, x, source):
        from scipy.linalg import solve
        from scipy.fft import fftn
        ids = np.flatnonzero(x)
        kernel = fftn(self._stencil.astype(np.complex128), axes=_AX)
        B = source.reshape(len(source), 3, -1)[:, :, ids].reshape(len(source), -1)
        A = _dense(self._stencil, self.n, ids) * (-self.alpha * np.tile(x[ids], 3))
        A.flat[::len(A)+1] += 1.
        field = solve(A, B.T, check_finite=True, overwrite_a=True).T
        chi = (self.alpha*x).reshape(self.shape)
        E = np.zeros_like(source, dtype=np.complex128)
        E.reshape(len(E), 3, -1)[:, :, ids] = field.reshape(len(E),3,-1)
        E = source + self._apply_green(E*chi, kernel=kernel)
        residual = E - source - self._apply_green(E*chi, kernel=kernel)
        err = self._norms(residual) / self._norms(source)
        self.ledger['direct_factorizations'] += 1
        assert np.max(err) < 1e-5
        return E, err

    def _field_solutions(self, x, source, initial, *, matched=False):
        try:
            return super()._field_solutions(x, source, initial, matched=matched)
        except ArithmeticError:
            if matched:
                raise
            return self.direct_support(x, source)


def _col(v):
    return v.reshape(-1, 1, 1, 1, 1)


def _norm(v):
    return torch.linalg.vector_norm(v.reshape(len(v), -1), dim=1)


def _dot(a,b):
    return (a.conj()*b).reshape(len(a), -1).sum(1)


def _div(a,b):
    tiny = b.abs() < 1.e-30
    return torch.where(tiny, 0., a/torch.where(tiny, 1., b))


class CUDAFixture(Fixture):
    """Independent batched BiCGStab columns plus stable fallback.

    Captured operations are independent of all targets and observations.
    Explicit host reads and the final CPU transfer synchronize all GPU work.
    """
    def __init__(self, n, f, held, graph=True):
        global torch
        import torch
        super().__init__(n, f, held=held)
        self.rhs = torch.as_tensor(self._B, device='cuda')
        self.norm_b = _norm(self.rhs)
        self.target = 2.5e-7*self.norm_b
        self.k128 = torch.fft.fftn(torch.as_tensor(self._stencil, device='cuda').to(torch.complex128), dim=_AX)
        self.k64 = self.k128.to(torch.complex64)
        self.chi = torch.zeros(self.shape, dtype=self.rhs.dtype, device='cuda')
        self.d = torch.ones_like(self.chi)
        self.E, self.r, self.p, self.v, self.shadow = (torch.zeros_like(self.rhs) for _ in range(5))
        self.rho, self.alpha_b, self.omega = (self.rhs.new_ones(len(self.rhs)) for _ in range(3))
        self.live = torch.ones_like(self.target, dtype=torch.bool)
        self.G = None
        self.capture = None
        self.chunk = 2
        if graph:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._steps()
                self._green(self.rhs.to(torch.complex128), self.k128)
            torch.cuda.current_stream().wait_stream(stream)
            self.capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.capture, stream=stream):
                self._steps()
            torch.cuda.synchronize()

    def _green(self, field, kernel):
        z = torch.fft.fftn(field, s=(self.pad,)*3, dim=_AX)
        w = torch.empty_like(z)
        for row,(a,b,c) in enumerate(((0,1,2), (1,3,4), (2,4,5))):
            w[:,row] = kernel[a]*z[:,0] + kernel[b]*z[:,1] + kernel[c]*z[:,2]
        n = self.n
        return torch.fft.ifftn(w, dim=_AX)[..., :n, :n, :n].contiguous()

    def _op(self, u):
        return u - self._green(self.chi*u, self.k64)

    def _steps(self):
        # Fixed-memory recurrence, captured on a side stream. Already converged
        # columns are held fixed. The state is restarted from the true residual.
        for _ in range(self.chunk):
            new = _dot(self.shadow, self.r)
            beta = _div(new, self.rho) * _div(self.alpha_b, self.omega)
            self.p.copy_(self.r + _col(beta)*(self.p - _col(self.omega)*self.v))
            ph = self.d*self.p
            self.v.copy_(self._op(ph))
            self.alpha_b.copy_(_div(new, _dot(self.shadow, self.v)))
            self.E.add_(torch.where(_col(self.live), _col(self.alpha_b)*ph, 0.))
            s = self.r - _col(self.alpha_b)*self.v
            self.live.logical_and_(_norm(s) > self.target)
            sh = self.d*s
            t = self._op(sh)
            self.omega.copy_(_div(_dot(t,s), _dot(t,t)))
            self.E.add_(torch.where(_col(self.live), _col(self.omega)*sh, 0.))
            self.r.copy_(torch.where(_col(self.live), s-_col(self.omega)*t, 0.))
            self.live.logical_and_(_norm(self.r) > self.target)
            self.rho.copy_(new)

    def _charge(self, calls):
        self.ledger['green_apply_calls'] += calls
        self.ledger['green_apply_rhs'] += calls*self.ports
        self.ledger['green_apply_padded_points'] += calls*self.ports*self.pad**3

    def _check(self, chi, field):
        self._charge(1)
        error = self.rhs - field + self._green(chi*field, self.k128)
        return error, _norm(error)/self.norm_b

    def _lu(self, chi):
        # Exact 5184 by 5184 discrete system. Factor once in complex64, then
        # perform iterative refinement against the complex128 FFT residual.
        if self.G is None:
            self.G = torch.as_tensor(_dense(self._stencil, self.n, np.arange(self.voxels)), device='cuda')
        A = self.G * (-chi.flatten().repeat(3).to(self.G.dtype))
        A.diagonal().add_(1.)
        LU, pivots = torch.linalg.lu_factor(A)
        self.ledger['direct_factorizations'] += 1
        def solve(r):
            b = r.reshape(self.ports, -1).T.to(self.G.dtype)
            ans = torch.linalg.lu_solve(LU, pivots, b)
            return ans.T.reshape(self.rhs.shape).to(torch.complex128)
        E = solve(self.rhs)
        for _ in range(3):
            r, err = self._check(chi, E)
            if err.max().item() <= 5e-7:
                return E, err
            E.add_(solve(r))
        return E, self._check(chi, E)[1]

    def _field_solutions(self, x, source, initial, *, matched=False):
        assert source is self._B and not matched
        self.ledger['forward_solve_rhs'] += self.ports
        start = perf_counter()
        chi = torch.as_tensor((self.alpha*x).reshape(self.shape), device='cuda')
        self.chi.copy_(chi)
        self.d.copy_(1./(1.-complex(self.self_term)*self.chi))
        self.E.copy_(self.rhs*self.d if initial is None else torch.as_tensor(initial, device='cuda'))
        for cap in (36, 60):
            self.r.copy_(self.rhs - self._op(self.E))
            self._charge(1)
            self.shadow.copy_(self.r)
            self.live.copy_(_norm(self.r) > self.target)
            self.p.zero_()
            self.v.zero_()
            self.rho.fill_(1)
            self.alpha_b.fill_(1)
            self.omega.fill_(1)
            for _ in range(cap//self.chunk):
                if not self.live.any().item():
                    break
                if self.capture is not None:
                    self.capture.replay()
                else:
                    self._steps()
                self.ledger['bicg_iterations'] += self.chunk
                self._charge(2*self.chunk)
            field = self.E.to(torch.complex128)
            _, err = self._check(chi, field)
            if err.max().item() <= 2.e-6:
                break
        else:
            field, err = self._lu(chi)
        E, errors = field.cpu().numpy(), err.cpu().numpy()
        if not np.isfinite(errors).all() or errors.max() > 3.e-6:
            raise ArithmeticError(f'CUDA VIE 未达精度 {errors.max():.3g}')
        self.ledger['original_audit_calls'] += 1
        self.ledger['original_audit_rhs'] += self.ports
        self.ledger['solve_wall_s'] += perf_counter()-start
        return E, errors


def fixtures(device, held=False, graph=True):
    freqs = FREQUENCIES if held else FIT_FREQS
    if device == 'cpu':
        return tuple(CertifiedCPU(12, f, held=held) for f in freqs)
    if device == 'mps':
        from mps_physics import MPSFixture
        return tuple(MPSFixture(12, f, held=held) for f in freqs)
    assert device == 'cuda'
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('需要 CUDA GPU')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    return tuple(CUDAFixture(12, f, held, graph=graph) for f in freqs)
