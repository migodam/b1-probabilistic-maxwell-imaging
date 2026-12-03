"""Create separate fit, holdout and material archives for the compact-array study."""
import os
from pathlib import Path
from time import perf_counter

for variable in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from compact_models import (GEOMETRIES, MATERIAL_NAMES, WIDTH, apertures, fine_open_port,
                            inverse, points, truth_material)
from graft_data import (COARSE_SIDE, FINE_SIDE, FREQUENCIES_HZ, LIGHT_M_S, N_PORTS, RAW_SIGMA,
                        atomic_npz, raw_covariance_factors, reference_metadata, shunt_loads)
from graft_instrument import physical_error_box
from run_classical_graft import dump_json

HERE = Path(__file__).resolve().parent
DATA = HERE / 'compact_data'
STATES = (0, 1, 2, 3, 4, 6)
OBS_IDS = tuple(name+'__'+boundary for name in MATERIAL_NAMES for boundary in GEOMETRIES)
SEED = 202612040241


def source():
    start = perf_counter()
    DATA.mkdir(exist_ok=True)
    scov, rcov, tcov = raw_covariance_factors()
    scov = scov[np.ix_(STATES, STATES)]
    factors = [np.linalg.cholesky(x) for x in (scov, rcov, tcov)]
    box = physical_error_box(N_PORTS)
    loads = shunt_loads()
    grid = points(FINE_SIDE, WIDTH)
    fine = np.array([truth_material(grid, q) for q in range(len(MATERIAL_NAMES))])
    r = FINE_SIDE//COARSE_SIDE
    coarse = fine.reshape((-1,COARSE_SIDE,r,COARSE_SIDE,r)).mean((2,4)).reshape((-1,COARSE_SIDE**2))
    centers, nodes, modes, widths = apertures()
    near_gap = []
    span = []
    for c in fine:
        support = grid[abs(c) >= .35]
        near_gap.append(float(np.min(cdist(nodes,support))))
        span.append(float(np.max(cdist(support,support))))
    receipt = []
    target_error = []
    phantoms = np.repeat(fine, len(GEOMETRIES), axis=0)
    mean = np.empty((2, len(OBS_IDS), len(STATES), N_PORTS, N_PORTS), complex)
    noise = np.empty_like(mean)
    z_b = np.empty((2, len(OBS_IDS), N_PORTS, N_PORTS), complex)
    z_t = np.empty_like(z_b)
    for m in range(len(MATERIAL_NAMES)):
        for band, frequency in enumerate(FREQUENCIES_HZ):
            rng = np.random.default_rng(np.random.SeedSequence([SEED,m,band]))
            shape = mean.shape[2:]
            eps = (rng.standard_normal(shape) + 1j*rng.standard_normal(shape)) / np.sqrt(2)
            eps = RAW_SIGMA * np.einsum('ab,ij,kl,bjl->aik', *factors, eps, optimize=True)
            wavelength = LIGHT_M_S/frequency
            for p, boundary in enumerate(GEOMETRIES):
                k = m*len(GEOMETRIES)+p
                tb, tt, e, wall_error = fine_open_port(float(frequency), boundary, fine[m])
                ub = inverse(tb)
                immittance = np.concatenate((ub[None] + loads, inverse(tt)[None]))
                clean = np.array([box.predict(u) for u in immittance])
                mean[band,k] = clean
                noise[band,k] = eps
                z_b[band,k], z_t[band,k] = tb, tt
                herm = (tt+tt.conj().T)/2
                counts = dict(
                    observation_id=OBS_IDS[k]+f'__{int(frequency/1e6)}mhz__compact_v1',
                    frequency_hz=float(frequency), material=MATERIAL_NAMES[m], geometry=boundary,
                    aperture_separation_min_over_lambda=float(np.min(
                        cdist(centers,centers)+np.eye(len(centers))*10)/wavelength),
                    aperture_width_mean_over_lambda=float(np.mean(widths)/wavelength),
                    minimum_material_to_aperture_m=near_gap[m],
                    minimum_material_to_aperture_over_lambda=near_gap[m]/wavelength,
                    approximate_reactive_near_zone_radius_over_lambda=float(1/(2*np.pi)),
                    target_diameter_over_lambda=span[m]/wavelength,
                    eps_r_peak=float(1 + fine[m].real.max()),
                    state_residual=e, dirichlet_residual=wall_error if boundary=='pec' else None,
                    min_target_impedance_passivity=float(np.min(np.linalg.eigvalsh(herm))),
                    maximum_wave_singular_value=float(np.linalg.svd(clean,compute_uv=False).max()),
                    wave_reciprocity_residual=float(np.max(np.linalg.norm(clean-clean.swapaxes(-1,-2),axis=(-2,-1)))),
                )
                if e > 1e-10 or counts['min_target_impedance_passivity'] <= 0 or counts['maximum_wave_singular_value'] >= 1:
                    raise RuntimeError(f'Invalid independent forward solution {counts}')
                receipt.append(counts)
                print(counts, flush=True)
    for index, filename in enumerate(('fit_observations.npz','frequency_holdout.npz')):
        frequency = FREQUENCIES_HZ[index]
        atomic_npz(DATA / filename, dict(
            frequency_hz=frequency, raw_obs=mean[index]+noise[index], scenario_ids=np.array(OBS_IDS),
            observation_ids=np.array([cid+f'__{int(frequency/1e6)}mhz__compact_v1' for cid in OBS_IDS]),
            loads=loads, covariance_state=scov, covariance_rx=rcov, covariance_tx=tcov,
            raw_sigma=RAW_SIGMA, port_centers=centers, aperture_nodes=nodes, aperture_modes=modes,
            **reference_metadata()))
    atomic_npz(DATA / 'truth_scoring.npz', dict(
        coarse=np.repeat(coarse, len(GEOMETRIES), axis=0), fine=phantoms, raw_clean=mean, raw_noise=noise,
        Z_b=z_b,Z_t=z_t, coarse_grid=points(COARSE_SIDE,WIDTH), fine_grid=grid,
        scenario_ids=np.array(OBS_IDS)))
    dump_json(DATA / 'forward_diagnostics.json', {'rows':receipt,'seconds':perf_counter()-start})


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        source()
