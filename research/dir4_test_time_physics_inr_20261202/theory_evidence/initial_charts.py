"""Compare the actual, same-constant initial material tangents on public constructed data."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import svd
from torch.func import functional_call, jacfwd, jvp

from counterexamples import find_project, norm, relative

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK))
from fields import Field, ParameterMap, Sampling
from fit import DESIGNS, schedule


def head_tangent(field, sampling, phase):
    names = list(dict(field.output.named_parameters()))
    values = list(field.output.parameters())
    lengths = [v.numel() for v in values]
    old = torch.cat([v.flatten() for v in values]).detach()
    def image(z):
        override = {"output."+name:piece.reshape_as(value)
                    for name, piece, value in zip(names, z.split(lengths), values, strict=True)}
        raw = functional_call(field, override, (sampling.coordinates, phase[0], phase[1]))
        return sampling.integrate(raw, phase[2])
    return image(old).detach().numpy(), jacfwd(image)(old).detach().numpy()


def main():
    clock = perf_counter()
    torch.set_num_threads(1)
    project = find_project(None)
    sys.path.insert(0, str(project / "research/base_polarization_20261202"))
    from analytic_audit import disk_ports
    from coarse import Coarse
    rows = []
    n, initial, upper = 24, .1, 7.
    tx = np.arange(8) * (2 * np.pi / 8)
    phi = np.linspace(-np.pi/2,np.pi/2,17)
    rx = 2.5 * np.stack((np.cos(phi),np.sin(phi)),axis=1)
    wave = Coarse("TM",n,2.,2 * np.pi,tx,rx,None,quadrature="square")
    expected = disk_ports("TM",2*np.pi,rx,tx,.26,3.4,center=(-.1,.08),max_order=24)
    common = wave.forward(np.full(n*n,initial), jac=True)
    # Coarse uses (y,x) memory order; Dir4 fields sample (x,y).
    J = common.jac.reshape(len(rx)*len(tx),n,n).transpose(0,2,1).reshape(-1,n*n)
    residual = (common.y-expected).ravel()
    Jreal = np.vstack((J.real,J.imag)) / norm(expected)
    rreal = np.r_[residual.real, residual.imag] / norm(expected)
    g = (J.conj().T @ residual).real / norm(expected)**2
    freq = np.rint(np.fft.fftfreq(n)*n)
    kx, ky = np.meshgrid(freq,freq,indexing="ij")
    non_dc = (kx != 0) | (ky != 0)
    torch_rng = torch.Generator().manual_seed(711)
    matched = {}
    for method in ["rff","siren","levelset","rff_matched","fourier_matched"]:
        design = DESIGNS[method]
        sampling = Sampling.build(n,design.q)
        field = Field(design.field,upper,seed=20261202,initial=initial,n=n)
        mapping = ParameterMap(field,sampling)
        program = schedule(design,100)
        for index in [0,len(program)-1]:
            _, phase = program[index]
            m, B = head_tangent(field,sampling,phase)
            U, s, _ = svd(B,full_matrices=False,check_finite=False)
            good = s > s[0]*1e-10
            if design.matched:
                matched[(method,index)] = (B, U[:,good])
            spectral = np.fft.fft2(B.reshape(n,n,-1),axes=(0,1))
            energy = np.square(np.abs(spectral))
            cutoff = [1,3,5,8][index]
            off = (np.abs(kx)>cutoff) | (np.abs(ky)>cutoff)
            out_band = float(energy[off].sum()/energy[non_dc].sum())
            delta = -(B @ (B.T @ g))
            power = np.abs(np.fft.fft2(delta.reshape(n,n)))**2
            js = svd(Jreal @ B,compute_uv=False,check_finite=False)
            dir_all = torch.randn(mapping.initial.shape,dtype=torch.float64,generator=torch_rng)
            _, real_jvp = jvp(lambda z:mapping.material(z, phase),(mapping.initial,),(dir_all,))
            olen = sum(p.numel() for p in field.output.parameters())
            # The output parameters are last in the flattened module enumeration.
            assert [s[0] for s in mapping.spec][-2:] == ["output.weight","output.bias"]
            check = relative(B @ dir_all[-olen:].numpy(),real_jvp.detach().numpy())
            rows.append(dict(method=method, phase=int(index+1), args=list(phase),q=design.q,
                             trainables=mapping.initial.numel(), nonhidden_parameter_columns=olen,
                             rank_relative_1e_10=int(np.count_nonzero(good)),
                             J_B_rank_relative_1e_10=int(np.count_nonzero(js>js[0]*1e-10)),
                             participation_rank=float(np.sum(s*s)**2 / np.sum(s**4)),
                             J_B_participation_rank=float(np.sum(js*js)**2 / np.sum(js**4)),
                             gradient_energy_in_tangent=float(norm(U[:,good].T @ g)**2/norm(g)**2),
                             non_dc_tangent_energy_outside_reporting_band=out_band,
                             non_dc_euclidean_update_energy_outside_reporting_band=float(
                                 power[off].sum()/power[non_dc].sum()),
                             max_abs_initial_chi_delta=float(np.max(np.abs(m-initial))),
                             check_head_only_vs_full_jvp=check))
    pairwise = []
    for stage in (0,3):
        a,u = matched[("rff_matched",stage)]
        b,v = matched[("fourier_matched",stage)]
        k, ell = a @ a.T, b @ b.T
        ku, lv = k @ g, ell @ g
        def physical_damped_step(q):
            jq = Jreal @ q
            return -q @ np.linalg.solve(jq.T @ jq + .01*np.eye(q.shape[1]), jq.T @ rreal)
        pairwise.append(dict(phase=stage+1, smaller_subspace_contained_fraction=float(
            norm(u.T @ v)**2 / min(u.shape[1],v.shape[1])),
            normalized_tangent_projector_difference=relative(u @ u.T,v @ v.T),
            normalized_trace_kernel_difference=relative(k/np.trace(k),ell/np.trace(ell)),
            euclidean_first_step_cosine=float(ku @ lv / (norm(ku)*norm(lv))),
            material_damped_GN_relative_difference=relative(physical_damped_step(u),physical_damped_step(v)),
            physical_GN_damping=.01))
    result = dict(scope="Frozen initial material at each phase, not fitted endpoints or blind trials",
                  n=n, upper=upper, chi0=initial, seed=20261202,
                  observation="Same independent analytic cylinder and 180-degree arc as coordinate_tangent",
                  units="Wave directions are real material contrast; K applies to bare Euclidean GD",
                  rank_threshold_relative=1e-10, rows=rows, paired=pairwise,
                  wall_seconds=perf_counter()-clock)
    (Path(__file__).resolve().parent/"initial_charts.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
