"""Local design diagnostic on an already exposed fitted material."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, svdvals

from acquisition import make_fixture
from blind_models import SIGMA, Chart, apply_load, make_array, upper_indices


def wave_rows(array, block, material, n, chart_variant):
    fixture = make_fixture(n, array, block, "pulse")
    chart = Chart(fixture.points, chart_variant)
    chi = chart.evaluate(material, fixture.frequency)
    dz, field, residual, _ = fixture.state(chi, tolerance=1e-9)
    tangent = chart.jacobian(material, field, fixture.h, fixture.frequency)
    _, waves = apply_load(fixture.background, dz, fixture.array, block, tangent=tangent)
    return fixture.array, waves / SIGMA, residual


def real_matrix(waves, array, block, group=None):
    i, j = upper_indices(array, block, group=group)
    complex_rows = np.moveaxis(waves[..., i, j], -2, -1).reshape(-1, waves.shape[-3])
    return np.concatenate((complex_rows.real, complex_rows.imag))


def stats(rows, held, ridge):
    spectrum = svdvals(rows)
    gram = rows.T @ rows + ridge * np.eye(rows.shape[1])
    posterior = cho_solve(cho_factor(gram), held.T)
    return dict(real_rows=rows.shape[0], retained_modes_rel_1e_8=int(np.sum(spectrum > 1e-8 * spectrum[0])),
                signal_modes_above_unit_ridge=int(np.sum(spectrum > np.sqrt(ridge))),
                effective_dimension=float(np.sum(spectrum**2 / (ridge + spectrum**2))),
                held_linear_variance=float(np.sum(held * posterior.T)))


def run(args):
    with np.load(args.prediction, allow_pickle=False) as data:
        name = str(data["observation_id"])
        if "dev" not in name:
            raise ValueError("Choose only a development prediction for this design calculation")
        material, variant = data["material"], str(data["chart"])
    rig = make_array(.025)
    training, raw, r1 = wave_rows(rig, "T100", material, args.n, variant)
    future, future_raw, r2 = wave_rows(rig, "H2", material, args.n, variant)
    held = real_matrix(future_raw, future, "H2")
    outcomes = {}
    for group in (None, "co", "cross"):
        first = real_matrix(raw[0:1], training, "T100", group)
        second = real_matrix(raw[1:2], training, "T100", group)
        outcomes[str(group or "all")] = {
            "one_state": stats(first, held, args.ridge),
            "repeat_same_state": stats(np.vstack((first, first)), held, args.ridge),
            "change_load": stats(np.vstack((first, second)), held, args.ridge),
        }
    result = dict(development_object=name, chart=variant, n=args.n, ridge=args.ridge,
                  state_max_relative_residual=float(max(r1, r2)), statistics=outcomes)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n", default=10, type=int)
    parser.add_argument("--ridge", default=20., type=float)
    run(parser.parse_args())
