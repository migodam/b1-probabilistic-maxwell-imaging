"""Fixed public acquisition geometry and independent TE development design."""

from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / "research/interface_oed_20261207"
for folder in (PREVIOUS, ROOT / "research/base_polarization_20261202",
               ROOT / "research/subcell_interface_inversion_20261202"):
    sys.path.insert(0, str(folder))

BASE = ROOT / ".artifacts/maxwell_interface_rank_20261208"
LEGAL = BASE / "te_legal"
SEALED = BASE / "te_sealed"
INVERSE = BASE / "te_inverse"
RESULT = BASE / "te_scores"
N = 32
K = 2 * np.pi
SIGMA = .010
FVM = (107, 151)
MATCHED = (.0625, 1.68, .94, 7.8)
RX_RADIUS = 1.48
IDS = [f"te_rank_20261208_t{number:02d}_cross" for number in range(1, 5)]
BASE_THETA = np.array([-.92, -.43, .16, .74, 1.33, 1.97])
BASE_RX = np.linspace(-1.23, 2.37, 10) + .019
BASE_GROUP = (1., BASE_THETA, BASE_RX)
PROPOSALS = {
    "low_freq": (.86, BASE_THETA, BASE_RX),
    "high_freq": (1.28, BASE_THETA, BASE_RX),
    "oblique": (1., BASE_THETA + np.pi - .195, BASE_RX + np.pi + .101),
}
DESIGN_HOLD = ((1., np.array([2.33, 3.69]), np.array([-2.63, -1.85, 2.82, 3.25, 3.82])),
               (1.39, np.array([2.25, 3.11]), np.array([-2.78, -1.79, 2.71, 3.62, 4.11])))
HOLD = {"hold_port": (1., np.array([2.61, 4.58]), np.array([-2.57, -1.56, 2.65, 3.17, 3.77])),
        "hold_freq": (1.44, np.array([2.81, 4.73]), np.array([-2.82, -1.67, 2.91, 3.57, 4.09]))}


def receivers(angle):
    direction = np.column_stack((np.cos(angle), np.sin(angle)))
    return RX_RADIUS * direction, direction[:, ::-1] * [-1., 1.]


def wave_solver(group, n=N, order=2):
    from forward import WaveSolver

    f, theta, angle = group
    xy, pol = receivers(angle)
    h, pml_start, pml_width, damping = MATCHED
    return WaveSolver("TE", theta, xy, pol, n=n, order=order, k=K*f, pml_start=pml_start,
                      pml_width=pml_width, damping=damping, exterior_h=h, exterior_ratio=2.5)


def pixel_coeff(chi, n=N):
    value = 1. / (1. + chi.reshape(n, n))
    return np.stack((value, value, np.zeros_like(value)), axis=-1)


def coordinates(n=N):
    axis = (np.arange(n) + .5) / n * 2 - 1
    return np.stack(np.meshgrid(axis, axis), axis=-1)


def anchor(p, n=N):
    xy = coordinates(n) - p[:2]
    c, s = np.cos(p[4]), np.sin(p[4])
    x, y = np.moveaxis(xy @ np.array([[c, -s], [s, c]]), -1, 0)
    radius = (x / p[2])**2 + (y / p[3])**2
    return p[5]*np.exp(-.85*radius)


def geometric_jacobian(group, p):
    wave = wave_solver(group)
    eps = pixel_coeff(anchor(p))
    solution = wave.solve(eps)
    material_jac = wave.jacobian(solution).reshape(-1, N, N, 3)
    shifts = np.eye(6) * 1e-5
    deps = np.stack([(pixel_coeff(anchor(p + step)) - pixel_coeff(anchor(p - step))) / 2e-5
                     for step in shifts], axis=-1)
    jac = np.einsum("rack,ackp->rp", material_jac, deps)
    return np.r_[jac.real, jac.imag] / SIGMA


def gain(fit, hold):
    _, singular, v = np.linalg.svd(fit, full_matrices=False)
    if singular[-1] <= 1e-11*singular[0]:
        return np.inf, float(singular[-1]/singular[0])
    return float(np.linalg.svd((hold @ v.T) / singular, compute_uv=False)[0]), float(singular[-1]/singular[0])


def choose_oed():
    records = {case: [] for case in ["repeat", *PROPOSALS]}
    for p in (np.array([-.07, .11, .29, .20, .28, 4.2]), np.array([.18, -.12, .35, .038, -.81, 5.1])):
        base = geometric_jacobian(BASE_GROUP, p)
        held = [geometric_jacobian(group, p) for group in DESIGN_HOLD]
        augmented = {"repeat": np.vstack((base, base))}
        augmented.update({key: np.vstack((base, geometric_jacobian(group, p)))
                          for key, group in PROPOSALS.items()})
        for key, fit in augmented.items():
            values = [gain(fit, h) for h in held]
            records[key].append({"gain": [v[0] for v in values], "relative_min_singular": values[0][1]})
    worst = {key: max(g for record in value for g in record["gain"]) for key, value in records.items()}
    choice = min(PROPOSALS, key=worst.get)
    return choice, {"chosen": choice, "per_anchor": records, "worst": worst,
                    "certified": worst[choice] <= 2 and worst[choice] < worst["repeat"]}


def group_from_packet(payload, view):
    return float(payload[f"{view}_f"]), payload[f"{view}_theta"], payload[f"{view}_angle"]


def map_descriptors(view, group):
    return {f"{view}_{key}": value for key, value in zip(("f", "theta", "angle"), group, strict=True)}
