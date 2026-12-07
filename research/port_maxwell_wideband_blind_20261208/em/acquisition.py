"""Shared forward acquisition with independent quadratures."""

from time import perf_counter

import numpy as np

from blind_models import WIDTH, CENTER, EPS_BACKGROUND, SIGMA, apply_load, frequency_for, select_array, upper_indices, passivity
from pec_vie import Fixture, gate, circuit_impedance, green_at
from pec_spectral import SpectralFFT


def make_fixture(n, array, block, scheme, workers=1, *, fixed_tuner=False, exact_port=False):
    instrument = select_array(array, block)
    frequency = frequency_for(block)
    tuning = None
    if fixed_tuner:
        green = green_at(1., EPS_BACKGROUND)
        _, tuning = circuit_impedance(green, instrument, 17)
    options = dict(frequency=frequency, eps=EPS_BACKGROUND, workers=workers, tuning=tuning)
    if scheme == "pulse":
        return Fixture(n, WIDTH, CENTER, instrument, kernel_order=4, port_order=8, circuit_order=17,
                       cell_rule="averaged" if exact_port else "helmholtz_average", **options)
    if scheme == "pulse_surface":
        return Fixture(n, WIDTH, CENTER, instrument, kernel_order=4, port_order=15, circuit_order=17,
                       cell_rule="surface_helmholtz", **options)
    if scheme == "spectral":
        return Fixture(n, WIDTH, CENTER, instrument, kernel_order=4, port_order=10, circuit_order=17,
                       cell_rule="point", kernel_type=SpectralFFT, **options)
    if scheme == "spectral_surface":
        return Fixture(n, WIDTH, CENTER, instrument, kernel_order=4, port_order=15, circuit_order=17,
                       cell_rule="surface", kernel_type=SpectralFFT, **options)
    raise ValueError(f"Unknown scheme {scheme}")


def records_at(fixture, block, chi):
    tic = perf_counter()
    dz, _, error, niter = fixture.state(chi, tolerance=2e-9)
    full, _ = apply_load(fixture.background, dz, fixture.array, block)
    drop, _ = apply_load(fixture.background, dz, fixture.array, block, "drop_feedback")
    no_cross, _ = apply_load(fixture.background, dz, fixture.array, block, "drop_cross")
    return dict(waves=full, drop_feedback=drop, drop_cross=no_cross,
                z=fixture.background, dz=dz, residual=error, iterations=niter, wall_seconds=perf_counter()-tic,
                centers=fixture.array.centers, widths=fixture.array.widths, axes=fixture.array.axes,
                frequency=fixture.frequency, reference=fixture.array.reference,
                solution_backend="metal_with_fp64_residual" if fixture.metal is not None else "cpu_fp64",
                **passivity(fixture.background + dz, full))


def independent_noise(matrix, seed):
    rng = np.random.default_rng(seed)
    p, q = np.triu_indices(matrix.shape[-1])
    z = (rng.normal(size=(len(matrix), len(p))) + 1j * rng.normal(size=(len(matrix), len(p)))) * SIGMA / np.sqrt(2)
    result = np.zeros_like(matrix)
    result[:, p, q] = result[:, q, p] = z
    return result


def qualify_pair(coarse, fine, array, block):
    all_rows = []
    for group in ("co", "cross"):
        if group == "co" and block in ("H1", "H2"):
            continue
        selection = upper_indices(array, block, group=group)
        for k in range(len(fine["waves"])):
            ref = fine["waves"][k]
            native = coarse["waves"][k]
            ablated = coarse["drop_feedback"][k]
            all_rows.append(dict(group=group, load=k, **gate(native-ref, ablated-native, selection, SIGMA)))
    return all_rows
