"""Paper A: matched full-port subspace DBIM and virtually loaded CIE-I.

run(method, task, snr, cap, entered) takes *only* a standard training Task.
The inverse calls never receive blind receiver rows or withheld frequencies.
See SUBSPACE_ZH.md for the specific adaptations and sensitivity of this test.
"""
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optimizer import D, M, State, Task, Trial, pair, rt, tg_current


def _noise(snr, count):
    return rt(10. ** (-np.asarray(snr, dtype=float) / 20.)).reshape(-1).expand(count)


def _deterministic(H, data, noise):
    """Truncated inverse action for the actual distorted receiver H.

    For a resolvable threshold use the 16 x 16 receiver Gram matrix. For
    tiny or zero nominal noise use direct SVD to avoid squaring condition.
    The threshold is relative to each specimen and each tone separately.
    """
    if bool((noise < 1.e-5).any()):
        return tg_current._dpcs(H, data, noise)[0]
    vals, U = torch.linalg.eigh(H @ H.mH)
    keep = vals > vals[..., -1:] * noise[:, None, None].square()
    wt = torch.where(keep, vals.reciprocal(), 0.)
    return H.mH @ (U @ (wt[..., None] * (U.mH @ data)))


class SubspaceTask(Task):
    """Keep the physical objective. Change the field in the DBIM update."""
    def __init__(self, task, noise):
        super().__init__(task.sys, task.obs, weight=task.weight)
        self.noise = noise

    def reduced(self, state):
        assert self.nf == self.sys.nf and not self.h and not self.tau
        W = state.W
        residual = state.T - self.target.squeeze(2)
        # Jd contains the complex loss factor. H uses ordinary reciprocity.
        Jd = _deterministic(W.mT, -residual, self.noise)
        rhs = self.sys.G @ Jd
        corr, err = state.solve(rhs)
        if bool((err > 3.e-8).any()) and state.acc == 1:
            corr, err = State(self.sys, state.x, 2).solve(rhs)
        scale = self.scale.squeeze(2)
        tx = (W + corr).unflatten(2, (self.sys.n, 3))
        rx = W.unflatten(2, (self.sys.n, 3))
        # This is a two-background *secant model*, not dT/dx.
        A = sum(rx[..., j, :, None] * tx[..., j, None, :] for j in range(3))
        A = (A.movedim(2, -1) * (self.sys.alpha * scale)[..., None]).flatten(1, 3)
        y = residual * scale
        return (torch.cat([A.real, A.imag], dim=1),
                torch.cat([pair(y.real), pair(y.imag)], dim=1),
                torch.maximum(err, state.error))


def loaded(task, h):
    """Exact finite-port closure of empty medium and observations in T units."""
    sy = task.sys
    B = sy.B[..., :M]
    T0 = sy.D[..., :M, :M]
    Tdata = task.target.squeeze(2)
    if h == 0:
        return sy.G, B, Tdata - T0
    T0h, L0 = D(T0, h)
    Bh = B @ L0
    Gh = sy.G + (1j * h * Bh) @ B.mT
    return Gh, Bh, D(Tdata, h)[0] - T0h


class LoadedCIETrial(Trial):
    first_load = 12.

    def aux(self, method, tv, nsteps, snr, csi_bp):
        assert method == 'CIE' and nsteps == 480
        noise = _noise(snr, self.count)
        self.submit(self.test(self.x0), 0, 0, torch.zeros_like(self.best))
        status = [''] * self.count
        for offset, h, limit in [(0, self.first_load, 120), (2, 0., 360)]:
            G, B, Y = loaded(self.task, h)

            def emit(x, j, k, value):
                # The score always uses the original physical port operator.
                self.submit(self.test(x), j + offset, k, value)

            # Restart the current in its own receiver subspace. Pass only
            # the best physical material available at this instant.
            stage = tg_current.solve('CIE', G, B, Y, self.task.sys.alpha.ravel(),
                                     self.x, tv.evaluate, emit, limit,
                                     noise_relative=noise, mixed=False)
            status = [f'{s}d{h:g}[{v}]' for s, v in zip(status, stage)]
            del G, B, Y
        self.stop = status


@torch.no_grad()
def run(method, task, snr, cap, entered):
    """Return a regular Trial object. entered is the pre-packet-read timestamp."""
    if task.groups is not None or task.obs.shape[2:] != (1, M, M):
        raise ValueError('Only calibrated full-port F16 packets are supported.')
    if method == 'SDBIM':
        tr = Trial(SubspaceTask(task, _noise(snr, len(task.obs))), cap=cap)
        tr.entered = entered
        return tr.run('DBIM', tv=.0016, steps=10)
    if method in ('VPD_CIE', 'CIE_Reset'):
        tr = LoadedCIETrial(task, cap=cap)
        tr.first_load = 12. if method == 'VPD_CIE' else 0.
        tr.entered = entered
        return tr.run('CIE', tv=.0016, snr=snr, auxsteps=480)
    raise ValueError(method)


@torch.no_grad()
def check_equations():
    """Tiny two-frequency PEC identities only. Does not read any specimen."""
    from optimizer import F, System, build, eye
    f = F[:2]
    sy = System([build(2, 300, f=f)], f)
    q = rt(np.linspace(.8, 5., 16).reshape(2, 8))
    x = .8 * q
    actual, st = State(sy, q, 0), State(sy, x, 0)
    task = Task(sy, actual.T.unsqueeze(2))
    noise = rt([.001, .001])
    sub = SubspaceTask(task, noise)
    sub.start(0., 0., sy.nf)
    j = sub.reduced(st)[0]
    H, e = st.W.mT, actual.T - st.T
    jd = _deterministic(H, e, noise)
    jref = tg_current._dpcs(H, e, noise)[0]

    def compare(name, result, reference):
        norm = torch.linalg.norm
        relative = float(norm(result - reference) / norm(reference))
        print(name, relative)
        if relative > 2.e-10 or not np.isfinite(relative):
            raise ArithmeticError(name)

    compare('TSVD', jd, jref)
    Wc = st.W + st.solve(sy.G @ jd)[0]
    dx = q - x
    pred = H @ (sy.alpha * dx.repeat_interleave(3, -1)[:, None, :, None] * Wc)
    pred = pred * sub.scale.squeeze(2)
    compare('secant', (j @ dx[..., None]).squeeze(2),
            torch.cat([pair(pred.real), pair(pred.imag)], 1))
    for h in (12., 0.):
        G, B, Y = loaded(task, h)
        U = B.mT @ (actual.X * torch.linalg.solve(eye(24) - G * actual.X.mT, B))
        compare(f'closure {h:g}', Y, U)


if __name__ == '__main__':
    check_equations()
