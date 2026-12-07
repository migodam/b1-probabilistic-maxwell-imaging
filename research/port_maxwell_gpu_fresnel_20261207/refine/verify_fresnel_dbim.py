"""Small synthetic checks of exact observation, reciprocity and masked 13-frequency LM."""

import argparse
import json
from pathlib import Path

import numpy as np

from fresnel_dbim import (
    Calibration, FIT_MHZ, FresnelDBIM, FresnelGeometry, FresnelPorts, LMOptions,
    StateSolution, contrast_at, wave_number,
)


class DenseOracle:
    """Independent explicit point-cell Maxwell discretization for a tiny grid."""
    def __init__(self, frequency, geometry):
        k = wave_number(frequency)
        pts = geometry.points
        v = pts[:, None, :] - pts[None, :, :]
        length = np.linalg.norm(v, axis=-1)
        diagonal = np.diag_indices(len(pts))
        length[diagonal] = 1
        unit = v / length[..., None]
        rr = unit[..., :, None] * unit[..., None, :]
        eye = np.eye(3)
        kr = k * length
        factor = geometry.h**3 * np.exp(1j * kr) / (4 * np.pi * length**3)
        tensor = factor[..., None, None] * (
            (kr**2 + 1j * kr - 1)[..., None, None] * eye
            + (3 - 3j * kr - kr**2)[..., None, None] * rr
        )
        tensor[diagonal] = (-1 / 3 + 1j * (k * geometry.h)**3 / (6 * np.pi)) * eye
        self.g = tensor.transpose(2, 0, 3, 1).reshape(3 * len(pts), -1)
        self.rows = 0

    def solve(self, contrast, incident, *, mode_ids):
        self.rows += len(mode_ids)
        flat = incident.reshape(len(incident), -1).T
        d = np.tile(contrast.ravel(), 3)[:, None]
        m = np.eye(self.g.shape[0]) - d * self.g
        right = d * flat
        current = np.linalg.solve(m, right)
        denom = np.maximum(np.linalg.norm(right, axis=0), np.finfo(float).tiny)
        residual = np.linalg.norm(m @ current - right, axis=0) / denom
        total = flat + self.g @ current
        return StateSolution(current.T.reshape(incident.shape), total.T.reshape(incident.shape), residual)


def _keys(frequency, pols):
    return np.asarray([
        [frequency, az, polar, receive, pol]
        for az, polar in [(0, 45), (80, 90), (120, 105), (240, 120)]
        for receive in [10, 110, 210, 320] for pol in pols
        if abs(az - receive) > 40
    ])


def _relative_error(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def verify():
    geo = FresnelGeometry(3, 0.051, tx_az_offset_deg=7., rx_az_offset_deg=-3.)
    frequency = 6250
    backend = DenseOracle(frequency, geo)
    rng = np.random.default_rng(20261208)
    shape = (2, geo.n, geo.n, geo.n)
    material = np.zeros(shape)
    material[:, 1, 1, 1] = (1.2, 0.06)
    material[:, 0, 1, 2] = (0.7, 0.03)
    direction = rng.normal(size=shape) * 0.1
    contrast = contrast_at(material, frequency)
    delta = contrast_at(direction, frequency)
    ports = FresnelPorts(geo, _keys(frequency, (0, 1)), dtype=np.complex128)
    state = ports.physical(contrast, backend, reciprocal=True, linearize=True)
    direct = ports.physical(contrast, backend, reciprocal=False)
    check = {"direct_vs_reciprocal_relative_l2": _relative_error(state.waveform, direct.waveform)}
    currents = backend.solve(contrast, ports.tx_incident, mode_ids=ports.tx_ids).current
    k = wave_number(frequency)
    independent = []
    for source, (_, _, _, az, _) in zip(ports.source_rows, ports.keys, strict=True):
        angle = np.deg2rad(az + geo.rx_az_offset_deg)
        receiver = geo.radius_m * np.array([np.cos(angle), np.sin(angle), 0.0])
        delta_r = receiver - geo.points
        distance = np.linalg.norm(delta_r, axis=-1)
        kr = k * distance
        unit = delta_r / distance[:, None]
        current = currents[source].reshape(3, -1).T
        radial = np.sum(unit * current, axis=1)
        factor = geo.h**3 * np.exp(1j * kr) / (4 * np.pi * distance**3)
        independent.append(-np.sum(factor * (
            (kr**2 + 1j * kr - 1) * current[:, 2]
            + (3 - 3j * kr - kr**2) * unit[:, 2] * radial
        )))
    check["independent_exact_receive_dyadic_relative_l2"] = _relative_error(
        direct.waveform, np.asarray(independent)
    )
    eps = 1e-5
    plus = ports.physical(contrast + eps * delta, backend, reciprocal=False).waveform
    minus = ports.physical(contrast - eps * delta, backend, reciprocal=False).waveform
    tangent = ports.jv(state.tx, state.rx, delta)
    check["direct_central_difference_relative_l2"] = _relative_error(tangent, (plus - minus) / (2 * eps))
    weights = rng.normal(size=len(tangent)) + 1j * rng.normal(size=len(tangent))
    for conjugate in (False, True):
        gain = 0.6 - 1.3j
        jv = gain * (tangent.conj() if conjugate else tangent)
        q = gain * weights.conj() if conjugate else gain.conjugate() * weights
        pulled = ports.jh(state.tx, state.rx, q)
        adapted = np.stack((pulled.real, (6000 / frequency) * pulled.imag))
        lhs = np.vdot(weights, jv).real
        rhs = np.vdot(adapted, direction).real
        check[f"real_adjoint_relative_error_conjugate_{conjugate}"] = float(
            abs(lhs - rhs) / max(abs(lhs), abs(rhs))
        )
    check["original_vie_residual_max"] = state.residual_max
    if (check["direct_vs_reciprocal_relative_l2"] > 1e-12
            or check["independent_exact_receive_dyadic_relative_l2"] > 1e-12
            or check["direct_central_difference_relative_l2"] > 1e-8
            or any(v > 1e-12 for k, v in check.items() if k.startswith("real_adjoint"))):
        raise RuntimeError(f"Fresnel derivative failed: {check}")

    held = _keys(8000, (0, 1))[::-1]
    keys = np.concatenate([_keys(f, (0,)) for f in FIT_MHZ])[::-1]
    for arm in ("raw_difference", "iop_processed"):
        cal = Calibration({
            "calibration_id": f"synthetic-{arm}",
            "observation": arm,
            "conjugate_model": arm == "raw_difference",
            "by_frequency": {str(f): {"gain_pp": [0.6, -1.3], "gain_tp": [-0.8, 0.9],
                                      "leak_tp_from_pp": [0.07, -0.05]}
                             for f in (*FIT_MHZ, 8000)},
        })
        oracle = FresnelDBIM(geo, cal, DenseOracle, dtype=np.complex128, reciprocal=False)
        y, _ = oracle.predict(material, keys, enforce_contract=False)
        held_y, _ = oracle.predict(material, held)
        inverse = FresnelDBIM(
            geo, cal, DenseOracle, dtype=np.complex128,
            options=LMOptions(steps=5, cg_steps=16, ridge=1e-5, smoothness=1e-5),
        )
        result = inverse.fit(keys, y)
        initial_fit = result.history[0]["weighted_fit_relative_l2"]
        fitted = _relative_error(result.fit_waveform, y)
        predicted, forecast = inverse.predict(result.material, held)
        held_error = _relative_error(predicted, held_y)
        check[arm] = {
            "fit_mhz": list(FIT_MHZ), "initial_relative_l2": initial_fit,
            "final_relative_l2": fitted, "synthetic_held_8ghz_pp_tp_relative_l2": held_error,
            "physical_acceptances": sum(row["event"] == "accepted" for row in result.history),
            "fit_seconds_cpu": result.fit_seconds, "predict": forecast,
            "stop_reason": result.stop_reason, "linearization_counts": inverse.calls,
        }
        if fitted >= 0.20 or held_error >= 0.35:
            raise RuntimeError(f"Synthetic joint-fit check failed: {check[arm]}")

    def unexpected_backend(*_):
        raise RuntimeError("Air must use the exact analytic background")

    stopped = FresnelDBIM(geo, cal, unexpected_backend, dtype=np.complex128,
                          options=LMOptions(budget_seconds=0)).fit(keys, y)

    class FailedAudit:
        def solve(self, contrast, incident, *, mode_ids):
            return StateSolution(contrast * incident, incident, np.ones(len(mode_ids)))

    failed = FresnelDBIM(geo, cal, lambda *_: FailedAudit(), dtype=np.complex128,
                         options=LMOptions(steps=1, trials_per_step=1)).fit(keys, y)
    check["zero_time_exact_air"] = stopped.stop_reason == "time_budget" and not np.any(stopped.material)
    check["failed_original_audit_preserves_air"] = (
        failed.stop_reason == "no_audited_lm_decrease"
        and not np.any(failed.material)
        and "original VIE residual" in failed.history[-1]["reject_reason"]
    )
    if not check["zero_time_exact_air"] or not check["failed_original_audit_preserves_air"]:
        raise RuntimeError("A candidate escaped the full physical audit or the time budget")
    return check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    result = json.dumps(verify(), indent=2, allow_nan=False) + "\n"
    args = parser.parse_args()
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
