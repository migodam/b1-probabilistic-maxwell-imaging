"""Independent dense total-field AD verification of the composed Maxwell-INR gradient."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from fields import Field, ParameterMap, Sampling
from em import Wave


def direct_matrix(problem):
    n = int(problem["n"])
    x, y = np.unravel_index(np.arange(n*n), (n,n))
    return torch.from_numpy(problem["kernel"][x[:, None]-x+n-1, y[:, None]-y+n-1])


def direct_loss(m, g, b, s, y, mask):
    ident = torch.eye(len(m), dtype=torch.complex128)
    total = torch.linalg.solve(ident - g*m[None, :], b)
    current = m[:, None] * total
    pred = (s @ current).T if s.ndim == 2 else torch.einsum("trp,pt->tr", s, current)
    return .5 * (pred[mask]-y[mask]).abs().square().sum() / y[mask].abs().square().sum()


def case(path, name, q, backend):
    start = perf_counter()
    with np.load(path, allow_pickle=False) as files:
        obs = dict(files)
    wave = Wave(obs, backend=backend)
    rng = torch.Generator().manual_seed(2026120204)
    field = Field(name, wave.chi_max, 1412, .3, n=wave.n)
    mesh = Sampling.build(wave.n, q)
    mapping = ParameterMap(field, mesh)
    params = mapping.initial.clone()
    params += .075*torch.randn(params.shape, generator=rng, dtype=params.dtype)
    params.requires_grad_(True)
    phase = (.6, 7., None)
    mat = mapping.material(params, phase)
    state = wave.solve(mat.detach().numpy())
    implicit_grad = torch.autograd.grad(mat, params, torch.from_numpy(wave.grad(state)))[0]
    g = direct_matrix(obs)
    b, s, y, mask = map(torch.from_numpy, (obs["b"], obs["s"], obs["y_train"], obs["train_mask"]))
    ref = direct_loss(mapping.material(params, phase), g, b, s, y, mask)
    grad = torch.autograd.grad(ref, params)[0]
    direction = grad / grad.norm()
    dh = 1e-5
    with torch.no_grad():
        abscissa = params+dh*direction, params-dh*direction
        eps = [mapping.material(p, phase) for p in abscissa]
        plus, minus = (direct_loss(m, g, b, s, y, mask) for m in eps)
        fd = float((plus-minus)/(2*dh))
    rel = float((grad-implicit_grad).norm()/grad.norm())
    derivative_delta = abs(fd - float(implicit_grad @ direction))/max(abs(fd), 1e-15)
    return dict(id=path.stem, n=wave.n, architecture=name, trainable_parameters=len(params),
                gauss_points=q*q, backend=backend, forward_relative_original_residual=state.residual,
                value_difference=abs(float(ref.detach())-wave.loss(state)),
                gradient_vector_relative_error=rel, central_fd_relative_error=derivative_delta,
                production_solves=dict(wave.counts), verification_wall_seconds=perf_counter()-start)


def main():
    torch.set_num_threads(1)
    here = Path(__file__).resolve().parent
    results = []
    for n, name, q, backend in [(24,"rff",1,"dense"), (24,"siren",1,"dense"),
                                (24,"levelset",3,"dense"), (32,"rff",3,"dense"),
                                (48,"rff",3,"nine_cpu")]:
        obs = next((here/"data/online").glob(f"*shell_TM*__n{n}.npz"))
        row = case(obs, name, q, backend)
        print(json.dumps(row), flush=True)
        results.append(row)
    passed = all(r["gradient_vector_relative_error"] < 1e-7 and r["central_fd_relative_error"] < 1e-5
                 for r in results)
    (here/"INR_VERIFICATION.json").write_text(json.dumps({"passed": passed, "cases": results}, indent=2)+"\n")
    if not passed:
        raise RuntimeError("The composed full-wave gradient did not pass double-precision cross-check")


if __name__ == "__main__":
    main()
