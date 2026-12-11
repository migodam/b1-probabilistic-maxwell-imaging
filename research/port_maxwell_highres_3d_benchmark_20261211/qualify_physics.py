"""Forward-only sphere check, separate from the benchmark objects and acquisitions."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from physics import ACTIVE, Fixture, _KERNEL


def terminal_checks(fft_workers):
    rng = np.random.default_rng(44)
    n, freq = 8, 4.60
    data = {}
    for fine in (False, True):
        fixture = Fixture(n, freq, fine=fine, held=True, fft_workers=fft_workers)
        x = 4.4 * (np.linalg.norm(fixture.points - .04, axis=1) < .35)
        full, tangent, cache, residual = fixture.evaluate(x, jac=True)
        full_audit = dict(fixture.last_audit)
        selected, short_tangent, short_cache, short_residual = fixture.evaluate(x, jac=True, selected=ACTIVE)
        block = np.ix_(ACTIVE, ACTIVE)
        other = Fixture(n, freq, fine=fine, fft_workers=fft_workers)
        without_probe = other.evaluate(x)[0]
        direction = rng.normal(size=x.size)
        eps = .003
        left = fixture.evaluate(x - eps * direction, cache=cache)[0]
        right = fixture.evaluate(x + eps * direction, cache=cache)[0]
        fd = (right - left) / (2 * eps)
        jets = tangent @ direction
        fields = cache["fields"]
        dchi = (fixture.alpha * direction).astype(np.complex64).reshape(fixture.shape)
        dsource = fixture._apply_green(dchi * fields)
        dfield, _ = fixture._field_solutions(x, dsource, None)
        dpolarization = fixture.alpha * (
            direction * fields.reshape(fixture.ports, 3, -1)
            + x * dfield.reshape(fixture.ports, 3, -1)
        )
        dz = fixture.port_factor * (fixture._B128_t @ dpolarization.reshape(fixture.ports, -1).T)
        explicit_tangent = fixture._terminal(cache["impedance"], dz[:, :, None])[1][:, :, 0]
        drive = np.eye(16)[:, ACTIVE]
        current = (drive - selected[:16, ACTIVE]) / 2
        port_field = (current.T @ fixture._B128_t[:16]).reshape(short_cache["fields"].shape)
        chi = (fixture.alpha * x).astype(np.complex64).reshape(fixture.shape)
        direct_field_error = short_cache["fields"] - fixture._apply_green(chi * short_cache["fields"]) - port_field
        row = {
            "n": n, "frequency_GHz": freq, "maximum_x": float(x.max()), "fine": fine,
            "VIE_residual": residual, "selected_VIE_residual": short_residual,
            "selected_forward_relative_error": float(
                np.linalg.norm(selected[:, ACTIVE] - full[:, ACTIVE]) / np.linalg.norm(full[:, ACTIVE])
            ),
            "selected_tangent_relative_error": float(
                np.linalg.norm(short_tangent[block] - tangent[block]) / np.linalg.norm(tangent[block])
            ),
            "selected_square_power_wave_rows": ACTIVE.tolist(),
            "H1_training_block_relative_change": float(
                np.linalg.norm(full[:16, :16] - without_probe) / np.linalg.norm(without_probe)
            ),
            "terminal_directional_derivative_relative_error": float(
                np.linalg.norm(fd - jets) / np.linalg.norm(jets)
            ),
            "independently_solved_directional_derivative_relative_error": float(
                np.linalg.norm(explicit_tangent - jets) / np.linalg.norm(jets)
            ),
            "selected_uneliminated_field_residual": float(
                np.max(fixture._norms(direct_field_error) / fixture._norms(port_field))
            ),
            "centered_step": eps, "full_audit": full_audit,
        }
        if not fine:
            predecessor = _KERNEL.Kernel3(n, fixture.side, fixture.k)
            wave = rng.normal(size=(3, 3) + fixture.shape) + 1j * rng.normal(size=(3, 3) + fixture.shape)
            previous = predecessor.apply(wave.transpose(2, 3, 4, 1, 0).reshape(n**3 * 3, 3))
            current = fixture._apply_green(wave.astype(np.complex64))
            current = current.transpose(2, 3, 4, 1, 0).reshape(previous.shape)
            row["previous_kernel_relative_error"] = float(
                np.linalg.norm(current - previous) / np.linalg.norm(previous)
            )
        data["fine" if fine else "coarse"] = row
    return data


def mie_cross_section(k, radius, epsilon_relative):
    order = np.arange(1, 17)
    x = k * radius
    m = np.sqrt(epsilon_relative)

    def riccati_j(t):
        j = spherical_jn(order, t)
        return t * j, j + t * spherical_jn(order, t, derivative=True)

    psi, dpsi = riccati_j(x)
    internal, dinternal = riccati_j(m * x)
    y = spherical_yn(order, x)
    outgoing = psi + 1j * x * y
    doutgoing = dpsi + 1j * (y + x * spherical_yn(order, x, derivative=True))
    a = (m * internal * dpsi - psi * dinternal) / (
        m * internal * doutgoing - outgoing * dinternal
    )
    b = (internal * dpsi - m * psi * dinternal) / (
        internal * doutgoing - m * outgoing * dinternal
    )
    weight = 2 * np.pi * (2 * order + 1) / k**2
    return float(weight @ (abs(a)**2 + abs(b)**2)), float(weight @ (a + b).real)


def sphere_contrast(fixture, radius, amplitude):
    distance = np.linalg.norm(fixture.points, axis=1)
    if not fixture.fine:
        return amplitude * (distance < radius)
    bound = np.sqrt(3) * fixture.h / 2
    filled = np.zeros(fixture.voxels)
    filled[distance <= radius - bound] = 1
    shell = (distance > radius - bound) & (distance < radius + bound)
    axis = (np.arange(8) + .5) / 8 - .5
    nodes = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    scan = fixture.points[shell, None] + fixture.h * nodes
    filled[shell] = (np.linalg.norm(scan, axis=2) < radius).mean(axis=1)
    return amplitude * filled


def computed_cross_sections(fixture, x):
    k, h = fixture.k, fixture.h
    cell_factor = np.sinc(k * h / (2 * np.pi))
    incident = np.zeros((1, 3, fixture.voxels), dtype=np.complex64)
    incident[0, 0] = np.exp(1j * k * fixture.points[:, 2])
    if fixture.fine:
        incident *= cell_factor
    source = incident.reshape((1, 3) + fixture.shape)
    field, residuals = fixture._field_solutions(x, source, None)
    xyz = fixture.points[x > 0]
    polarization = (fixture.alpha * x * field.reshape(3, -1)).T[x > 0]
    forward = (np.exp(-1j * k * xyz[:, 2]) @ polarization)[0] * h**3
    if fixture.fine:
        forward *= cell_factor
    extinction = k * forward.imag

    z, w = np.polynomial.legendre.leggauss(20)
    phi = np.arange(40) * (2 * np.pi / 40)
    z, phi = np.meshgrid(z, phi, indexing="ij")
    radial = np.sqrt(1 - z**2)
    directions = np.stack((radial * np.cos(phi), radial * np.sin(phi), z), -1).reshape(-1, 3)
    angular_weights = np.repeat(w, 40) * (2 * np.pi / 40)
    intensity = np.empty(len(directions))
    for start in range(0, len(directions), 64):
        section = slice(start, start + 64)
        look = directions[section]
        dipoles = np.exp(-1j * k * (look @ xyz.T)) @ polarization
        transverse = dipoles - look * np.sum(look * dipoles, axis=1)[:, None]
        if fixture.fine:
            transverse *= np.prod(np.sinc(k * h * look / (2 * np.pi)), axis=1)[:, None]
        intensity[section] = np.sum(abs(transverse)**2, axis=1)
    scattering = (k**2 * h**3 / (4 * np.pi))**2 * (angular_weights @ intensity)
    return float(scattering), float(extinction), float(max(residuals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fft-workers", type=int, default=1)
    args = parser.parse_args()
    freq, radius, amplitude = 3.35, .24, 1.7
    exact_sca, exact_ext = mie_cross_section(
        2 * np.pi * freq / 3, radius, 1 + amplitude * (1 + .02j * 3 / freq)
    )
    result = {
        "sphere": {"frequency_GHz": freq, "radius_in_lambda_at_3GHz": radius, "x": amplitude},
        "cross_sections_unit": "lambda_at_3GHz squared",
        "Mie": {"scattering": exact_sca, "extinction": exact_ext},
        "discretizations": [],
    }
    for n, fine in [(10, False), (16, False), (16, True), (24, True), (32, True)]:
        started = perf_counter()
        fixture = Fixture(n, freq, fine=fine, fft_workers=args.fft_workers)
        x = sphere_contrast(fixture, radius, amplitude)
        sca, ext, residual = computed_cross_sections(fixture, x)
        row = {
            "n": n, "fine_galerkin": fine, "scattering": sca, "extinction": ext,
            "scattering_relative_error": abs(sca / exact_sca - 1),
            "extinction_relative_error": abs(ext / exact_ext - 1),
            "volume_relative_error": abs(x.sum() * fixture.h**3 / (amplitude * 4 / 3 * np.pi * radius**3) - 1),
            "maximum_original_VIE_residual": residual, "seconds": perf_counter() - started,
            "backend_ledger": dict(fixture.ledger),
        }
        result["discretizations"].append(row)
        print(json.dumps(row), flush=True)
    result["terminal_checks"] = terminal_checks(args.fft_workers)
    print(json.dumps(result["terminal_checks"]), flush=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
