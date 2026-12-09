"""Compare two independent per-code volume solves with cached Schur in physical waves."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

from window import ACTIVE, CODES, hardware_loads, make_model, read_json, read_npz, write_json

import numpy as np
from scipy.linalg import solve

from benchmark import _single_thread_policy, _system_description, cached_schur, cached_wave, independent_volume
from design import material
from forward import VECTOR_GAIN
from network import gamma_to_z
from score_window import save_csv


def waveport_volume(model, x, active, gamma, jac=True):
    """Eliminate the local feed first, then solve a new wave-port VIE for each code."""
    x = x.ravel()
    cells = np.flatnonzero(x)
    support = (3 * cells[:, None] + np.arange(3)).ravel()
    polar = model._beta * np.repeat(x[cells], 3)
    b_s = model._b[support]
    c_s = model._c[:, support]
    g_s = model._g[np.ix_(support, support)]
    hidden = np.setdiff1d(np.arange(model.ports), active)
    drive = 2 * np.eye(model.ports)[:, active]
    units = np.ones(model.ports, complex)
    waves, tangents = [], []
    gain = getattr(model, "gain", VECTOR_GAIN)
    for code in gamma:
        units[hidden] = gamma_to_z(code)
        feed = model._feed + np.diag(units)
        feed_inverse = solve(feed, np.column_stack((drive, c_s)), check_finite=False)
        drive_i, returned_i = np.split(feed_inverse, [len(active)], axis=1)
        loaded = np.eye(len(support)) - (g_s - b_s @ returned_i) * polar
        field = solve(loaded, b_s @ drive_i, check_finite=False) if len(support) else loaded @ (b_s @ drive_i)
        current = polar[:, None] * field
        port_current = drive_i - returned_i @ current
        waves.append(np.eye(len(active)) - port_current[active])
        if jac:
            total = model._b @ port_current + model._g[:, support] @ current
            e = total.reshape(-1, 3, len(active))
            tangents.append((-gain * model.voxel * model._beta / 2.) * np.einsum("mci,mcj->ijm", e, e))
    return np.stack(waves), np.stack(tangents) if jac else None


def prepare_waveport(model, active, gamma):
    """Compile every code's complete loaded Green operator once for fair online timing."""
    drive = 2 * np.eye(model.ports)[:, active]
    hidden = np.setdiff1d(np.arange(model.ports), active)
    units = np.ones(model.ports, complex)
    prepared = []
    seconds = perf_counter()
    for code in gamma:
        units[hidden] = gamma_to_z(code)
        feed_inverse = solve(model._feed + np.diag(units), np.column_stack((drive, model._c)),
                             check_finite=False)
        drive_i, feedback_i = np.split(feed_inverse, [len(active)], axis=1)
        prepared.append((model._g - model._b @ feedback_i, model._b @ drive_i,
                         np.eye(len(active)) - drive_i[active], feedback_i[active]))
    return prepared, perf_counter() - seconds, sum(a.nbytes for term in prepared for a in term)


def precompiled_waveport(model, x, prepared):
    """Per-code volume solves after paying independent loaded VGF precomputation."""
    x = x.ravel()
    cells = np.flatnonzero(x)
    support = (3 * cells[:, None] + np.arange(3)).ravel()
    polar = model._beta * np.repeat(x[cells], 3)
    waves, tangents = [], []
    gain = getattr(model, "gain", VECTOR_GAIN)
    for green, drive, bare, feedback in prepared:
        operator = np.eye(len(support)) - green[np.ix_(support, support)] * polar
        field = solve(operator, drive[support], check_finite=False) if len(support) else drive[support]
        current = polar[:, None] * field
        waves.append(bare + feedback[:, support] @ current)
        total = drive + green[:, support] @ current
        electric = total.reshape(-1, 3, drive.shape[1])
        tangents.append((-gain * model.voxel * model._beta / 2.) *
                        np.einsum("mci,mcj->ijm", electric, electric))
    return np.stack(waves), np.stack(tangents)


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def compare(directories, output, repetitions, ron, loss, use_best=False):
    output.mkdir(parents=True, exist_ok=True)
    policy = _single_thread_policy()
    rows, raw = [], []
    for directory in directories:
        contract = read_json(directory / "contract.json")
        legal = read_npz(directory / "legal.npz")
        model = make_model(contract["geometry"], geometry_config=contract["geometry_config"])
        model._feed = model._feed + legal["z_empty_fine"] - legal["z_empty_coarse"]
        x = material(model, -1) + .03
        planned = [(na, k, ron, loss) for na in ACTIVE for k in CODES]
        if use_best:
            best = read_json(directory / "scores" / "summary.json")["bridge_choice"]
            planned = [tuple(best[key] for key in ("na", "k", "ron", "loss"))] if best else []
        for na, k, code_ron, code_loss in planned:
            active = ACTIVE[na]
            gamma = hardware_loads(legal[f"p{na}_code"][:k], ron=code_ron, loss=code_loss)
            zload = gamma_to_z(gamma)
            compiled, compile_seconds, compile_bytes = prepare_waveport(model, active, gamma)
            arms = {
                "waveport_per_code": lambda: waveport_volume(model, x, active, gamma),
                "augmented_per_code": lambda: independent_volume(model, x, active, zload)[:2],
                "precompiled_waveport": lambda: precompiled_waveport(model, x, compiled),
                "cached_wave": lambda: cached_wave(model, x, active, gamma),
                "cached_schur": lambda: cached_schur(model, x, active, zload),
            }
            outputs = {key: arm() for key, arm in arms.items()}
            wave, tangent = outputs["waveport_per_code"]
            max_wave = max(relative(result[0], wave) for result in outputs.values())
            max_tangent = max(relative(result[1], tangent) for result in outputs.values())
            if max_wave > 1e-9 or max_tangent > 1e-8:
                raise ArithmeticError(f"{directory.name}, {na}, {k}: incompatible physical derivatives")
            m = []
            order = tuple(arms)
            for repetition in range(repetitions):
                start_order = order if repetition % (2 * len(arms)) < len(arms) else tuple(reversed(order))
                order_index = repetition % len(arms)
                order_remaining = start_order[order_index:] + start_order[:order_index]
                for ordinal, method in enumerate(order_remaining):
                    start_cpu, start = process_time(), perf_counter()
                    arms[method]()
                    wall, cpu = perf_counter() - start, process_time() - start_cpu
                    separate = method.endswith("per_code") or method == "precompiled_waveport"
                    row = dict(fixture=directory.name, na=na, k=k, ron=code_ron, loss=code_loss,
                               method=method, repetition=repetition,
                               order=ordinal, wall=wall, cpu=cpu,
                               volume_factorizations=k if separate else 1,
                               volume_right_sides=k * na if separate else model.ports)
                    m.append(row)
            raw.extend(m)
            med = {method: float(np.median([row["wall"] for row in m if row["method"] == method]))
                   for method in arms}
            fit_row = dict(fixture=directory.name, na=na, k=k, ron=code_ron, loss=code_loss, **med,
                           waveport_schur_speedup=med["waveport_per_code"] / med["cached_schur"],
                           waveport_wave_speedup=med["waveport_per_code"] / med["cached_wave"],
                           precompiled_wave_speedup=med["precompiled_waveport"] / med["cached_wave"],
                           loaded_vgf_compile_seconds=compile_seconds, loaded_vgf_compile_bytes=compile_bytes,
                           augmented_wave_speedup=med["augmented_per_code"] / med["cached_wave"],
                           max_wave_relative=max_wave, max_tangent_relative=max_tangent,
                           all_loaded_max_sigma_s=float(np.max(np.linalg.norm(wave, 2, axis=(1, 2)))),
                           precompute_seconds=model.setup_seconds)
            rows.append(fit_row)
            print(directory.name, na, k, fit_row["precompiled_wave_speedup"], flush=True)
    save_csv(output / "timing.csv", rows)
    save_csv(output / "timing_runs.csv", raw)
    write_json(output / "timing_receipt.json", {"hardware": _system_description(), "numeric_threads": policy,
                                                  "repetitions": repetitions, "fixture_count": len(directories),
                                                  "positive_background_contrast": .03})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--ron", type=float, default=2.)
    parser.add_argument("--loss", type=float, default=1.)
    parser.add_argument("--use-best", action="store_true")
    args = parser.parse_args()
    compare(args.directories, args.output, args.repetitions, args.ron, args.loss, args.use_best)


if __name__ == "__main__":
    main()
