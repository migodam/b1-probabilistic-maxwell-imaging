"""Fixed-material spectral experiments. Labels here never enter an inverse route."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy import fft, linalg
from scipy.sparse.linalg import splu
from scipy.special import jv
import torch

from pcie_single import HERE, geometry, load_original
from pcie_core import PDEMetric, MetricSettings
from data.pcie_data_truth import load_score_case
from gpu_solver import TorchPorts, TorchGreen
from large_data import DOMAIN_SIZE, coords, make_kernel, receiver_matrix, source_matrix
from large_helmholtz import _components
from physics_avl_cie import receiver_modes
from part1_io import save_npz, write_json


def synthesize_spectral_case(side, electrical, morphology):
    """A prescribed material for operator tests with a standard acquisition."""
    k = 2*np.pi*electrical/DOMAIN_SIZE
    centers = coords(side)
    x, y = centers.T
    r = np.hypot(x, y)
    angle = np.arctan2(y, x)
    if morphology == "cavity":
        distance = ((abs(x)/.34)**6 + (abs(y+.03)/.31)**6)**(1/6)
        material = 8.*((distance > .64) & (distance < 1.) & ~((x > .18) & (abs(y) < .08)))
    else:
        upper = (r > .27) & (r < .43) & (np.cos(angle+.7) < .79)
        inner_r = np.hypot(x-.065, y+.055)
        lower = (inner_r > .094) & (inner_r < .19) & (np.sin(angle-.3) > -.82)
        material = 12.*upper + 9.*lower
    theta = np.arange(24)*2*np.pi/24
    tx = theta[::2]
    radius = DOMAIN_SIZE/(side*np.sqrt(np.pi))
    s, b = receiver_matrix(centers, side, electrical, theta), source_matrix(centers, electrical, tx)
    # Only the unit of the data term is needed with a prescribed material.
    y = np.ones((s.shape[0], b.shape[1]), complex)
    return SimpleNamespace(id=f"{electrical}lambda_{morphology}_{side}", shape=(side, side),
                           k0=k, roi_L=DOMAIN_SIZE, radius=radius, _kernel0=make_kernel(side, electrical),
                           S=s, B=b, Y=y, mask=np.ones(y.shape, bool), measured=False, delta=None,
                           metadata={}), material


def currents(case, modes):
    _, groups = receiver_modes(case, 15, Counter())
    basis = next(v for tx, v in groups if 0 in tx)
    axes = np.r_[np.arange(modes), np.arange(case.shape[0]-modes, case.shape[0])]
    a, b = np.meshgrid(axes, axes, indexing="ij")
    kernel = np.zeros((len(axes)**2, *case.shape), complex)
    kernel[np.arange(len(kernel)), a.ravel(), b.ravel()] = 1
    f = fft.ifft2(kernel, norm="ortho").reshape(len(kernel), -1).T
    hard = f - basis @ (basis.conj().T @ f)
    return {"hard": hard, "soft": np.column_stack((hard, basis))}


def eig(matrix):
    return linalg.eigvalsh((matrix+matrix.conj().T)*.5, check_finite=False)


def normal(x):
    return x.conj().T @ x


def spectra(case, material, modes, beta):
    start = perf_counter()
    geom = geometry(case)
    m, n = material.reshape(-1), material.size
    state = float(np.linalg.norm(case.B[:, 0])**-2)
    mask = case.mask[:, 0]
    s = case.S[mask] / np.linalg.norm(case.Y[mask, 0])
    weight = np.sqrt(state)*(beta/(1+beta*m))
    old_l, new_l = _components(case.shape, m, case.k0, case.roi_L, case.radius, 4)
    a0, am = splu(old_l), splu(new_l)
    shift = np.pi*case.radius**2/(case.roi_L/case.shape[0])**2
    kr = case.k0*case.radius
    shift *= 2*jv(1, kr)/kr*case.k0**2

    def p(x, *, adjoint=False):
        if adjoint:
            return x-shift*am.solve(m[:, None]*x, "H")
        return x-shift*m[:, None]*am.solve(x)

    def b0(x):
        return p(p(x, adjoint=True)/weight[:, None]**2)

    q = b0(s.conj().T)
    chol = linalg.cho_factor(np.eye(len(s)) + s @ q, check_finite=False)

    def b_wood(x):
        return b0(x)-q @ linalg.cho_solve(chol, q.conj().T @ x, check_finite=False)

    device_green = TorchGreen(geom["kernel"], case.shape, Counter(), dtype=torch.complex128)
    def g(x):
        return device_green.apply(torch.from_numpy(np.ascontiguousarray(x))).numpy()

    def action(x):
        return x-m[:, None]*g(x)

    def fd_action(x):
        return x+shift*m[:, None]*a0.solve(x)

    def sqrt_normal(action, basis):
        return np.vstack((weight[:, None]*action(basis), s @ basis))

    def transformed(h, b):
        root = linalg.cholesky((b+b.conj().T)*.5, lower=True, check_finite=False)
        return eig(root.conj().T @ h @ root)

    histogram = {}
    probed = {}
    for name, t in currents(case, modes).items():
        # QR here is a measurement coordinate. The production optimizer remains in native Fourier+V coordinates.
        u, singular, _ = linalg.svd(t, full_matrices=False, check_finite=False)
        valid = singular > 1e-11*singular[0]
        b = u[:, valid]
        c_native = sqrt_normal(action, t)
        c_physical = sqrt_normal(action, b)
        h = normal(c_physical)
        hfd = normal(sqrt_normal(fd_action, b))
        raw = normal(c_native)
        state_inverse = normal(p(b, adjoint=True)/weight[:, None])
        w_inverse = b.conj().T @ b_wood(b)
        state_native = normal(p(t, adjoint=True)/weight[:, None])
        wood_native = t.conj().T @ b_wood(t)
        raw_rank = eig(raw)[-len(b.T):]
        if np.count_nonzero(valid) != t.shape[1]:
            # Null coordinate rotations are only for evaluating nonzero spectrum.
            evals, vecs = linalg.eigh(raw, check_finite=False)
            vr = vecs[:, -len(b.T):]
            raw = vr.conj().T @ raw @ vr
            state_native, wood_native = (vr.conj().T @ metric @ vr for metric in (state_native, wood_native))
        histogram.update({f"{name}_raw_native": raw_rank, f"{name}_raw_orthonormal": eig(h),
                          f"{name}_state_native": transformed(raw, state_native),
                          f"{name}_wood_native": transformed(raw, wood_native),
                          f"{name}_state_projected": transformed(h, state_inverse),
                          f"{name}_wood_projected": transformed(h, w_inverse),
                          f"{name}_restricted_fd_wood": linalg.eigvalsh(h, hfd, check_finite=False)})
        probed[name] = dict(native_columns=t.shape[1], rank=int(valid.sum()))
    if n <= 1024:
        eye = np.eye(n, dtype=np.complex128)
        c = sqrt_normal(action, eye)
        h = normal(c)
        r = p(eye)/weight[None, :]
        ar = weight[:, None]*action(r)
        pr = s @ r
        lumped = normal(ar)+normal(pr)
        histogram["full_raw"] = eig(h)
        histogram["full_state"] = eig(lumped)
        histogram["full_wood"] = linalg.eigvalsh(lumped, eye+normal(pr), check_finite=False)
        probed["full"] = dict(defect_norm=float(linalg.svdvals(ar-eye, check_finite=False)[0]),
                              state_cond_A=float(np.linalg.cond(action(eye))))
    rng = np.random.default_rng(202612021)
    test = rng.normal(size=(n, 3))+1j*rng.normal(size=(n, 3))
    engine_case = Counter()
    pin = torch.as_tensor(case.B[:, :3].copy())
    ports = TorchPorts(case.S, case.Y[:, :3], case.mask[:, :3], dtype=torch.complex128)
    metric = PDEMetric(geom, ports, torch.linalg.vector_norm(pin, dim=0).square().reciprocal(),
                       engine_case, MetricSettings("woodbury"))
    mf = torch.as_tensor(m.copy())
    metric.update(mf, beta)
    obtained = metric.apply(torch.as_tensor(test)).numpy()
    if not np.allclose(ports.wd.numpy()[0], 1/np.linalg.norm(case.Y[:, 0])**2):
        raise ValueError("First source normalisation differs")
    rebased = b_wood(test[:, :1])
    direct = np.linalg.norm(obtained[:, :1]-rebased)/np.linalg.norm(rebased)
    linerror = np.linalg.norm(metric.engine.precondition(torch.as_tensor(test)).numpy()-p(test))/np.linalg.norm(p(test))
    metric.close()
    evs = {key: dict(kappa=float(value[-1]/value[0]), minimum=float(value[0]), maximum=float(value[-1]),
                     percentiles=np.percentile(value, [1, 5, 50, 95, 99]).tolist())
           for key, value in histogram.items()}
    return histogram, dict(case=case.id, side=case.shape[0], beta=beta, mf=modes, groups=probed,
                           production_P_vs_sparse_reference=float(linerror),
                           production_woodbury_vs_numpy=float(direct), eigen=evs,
                           spectrum_wall_s=perf_counter()-start, counts=dict(engine_case))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE/"spectrum")
    parser.add_argument("--only", choices=("austria", "large"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    tests = []
    if args.only != "large":
        for label in ("austria_eps4_400MHz", "austria_eps7_400MHz"):
            case = load_original(label)
            tests.append((case, load_score_case(label).material, 7))
    if args.only != "austria":
        tests.extend((*synthesize_spectral_case(side, size, kind), modes)
                     for side, size, kind, modes in ((48, 4, "cavity", 8), (60, 6, "multiple_rings", 9)))
    for case, material, modes in tests:
        values, detail = spectra(case, material, modes, 6.)
        save_npz(args.out/(case.id+".npz"), material=material, **values)
        write_json(args.out/(case.id+".json"), detail)
        print(case.id, {key: round(v["kappa"], 3) for key, v in detail["eigen"].items()}, flush=True)


if __name__ == "__main__":
    main()
