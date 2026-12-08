#!/usr/bin/env python3
"""Paired timing and parity checks on a fixed development contrast.

Every timed call starts from a material array and finishes with the full
complex active power-wave block and its Jacobian for every load pattern.
Fixture setup, code creation, warm-up, audits and CSV writing are separate.
"""

import argparse
import csv
from ctypes import CDLL, c_int, c_uint
from ctypes.util import find_library
from itertools import permutations
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter, process_time

THREAD_VARIABLES = (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
)
for variable in THREAD_VARIABLES:
    os.environ[variable] = "1"

import numpy as np
import scipy
from threadpoolctl import threadpool_info, threadpool_limits

from forward import build
from network import gamma_to_z, load, z_to_s


BUDGETS = (10, 30, 60)
LAYOUTS = {
    "te": ((2, 9), (2, 6, 9, 13)),
    "vector": ((1, 8), (1, 4, 7, 8)),
}
ARMS = ("independent_volume", "cached_wave_lft", "cached_impedance_schur")
FALLBACK_GAMMA = np.array([-.70 + .12j, .10 + .52j, .77 - .18j])


def development_material(model):
    """One public smooth profile in box coordinates, with a weak pedestal."""
    dimension = len(model.shape)
    lower = np.array([a[0] - .5 * (a[1] - a[0]) for a in model.axes])
    upper = np.array([a[-1] + .5 * (a[1] - a[0]) for a in model.axes])
    axes = [2 * (a - l) / (u - l) - 1 for a, l, u in zip(model.axes, lower, upper)]
    coord = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    primary = np.maximum(1 - np.sum(
        ((coord - np.array([-.23, .11, .13])[:dimension])
         / np.array([.66, .48, .68])[:dimension])**2, axis=-1
    ), 0)
    secondary = np.maximum(1 - np.sum(
        ((coord - np.array([.33, -.24, -.27])[:dimension])
         / np.array([.36, .44, .43])[:dimension])**2, axis=-1
    ), 0)
    return .08 + 2.2 * primary**2 + .9 * secondary**2


def load_codes(ports, active, load_source):
    hidden = len(ports) - len(active)
    rng = np.random.default_rng(20261209 + 99 * len(ports) + len(active))
    # Sampling over code integers avoids duplicates and makes shorter budgets
    # exact prefixes of the same run.
    numbers = rng.choice(3**hidden, size=max(BUDGETS), replace=False)
    codes = (numbers[:, None] // 3**np.arange(hidden)) % 3
    if load_source == "study":
        from design import loads

        gamma = loads(codes, frequency=1., ron=3.5, loss=0.)
    else:
        gamma = FALLBACK_GAMMA[codes]
    gamma = np.asarray(gamma, dtype=complex)
    if gamma.shape != codes.shape or np.any(np.abs(gamma) >= 1):
        raise ValueError("each benchmark code requires a strictly passive reflection")
    return codes, gamma


def _parity(left, right):
    return float(np.linalg.norm(left - right) / max(np.linalg.norm(right), 1e-30))


def independent_volume(model, x, active, terminations, *, audit=False, jac=True):
    waves, tangents, states = [], [], []
    for terms in terminations:
        z, dz = model.loaded_volume(x, active, terms, jac=jac, audit=audit)
        wave, tangent = z_to_s(z, dz)
        waves.append(wave)
        if jac:
            tangents.append(tangent)
        if audit:
            states.append(model.last_audit)
    return np.asarray(waves), np.asarray(tangents) if jac else None, states


def cached_wave(model, x, active, gamma, *, jac=True):
    z, dz = model.forward(x, jac=jac)
    scattering, sensitivity = z_to_s(z, dz)
    return load(scattering, active, gamma, sensitivity)


def cached_schur(model, x, active, terminations):
    """Alternative open-Z reduction with one material factorization.

    For normalized impedances let T be the active-current embedding
    (I, -(Z_PP+Z_load)^(-1) Z_PA). Q = T (Z_eff + I)^(-1) maps incident
    active waves to the current basis used in Z. The differential wave
    impedance transform is 2 Q^T dZ Q.
    """
    z, dz = model.forward(x, jac=True)
    hidden = np.setdiff1d(np.arange(model.ports), active)
    count = len(terminations)
    na, nh = len(active), len(hidden)
    m = dz.shape[-1]
    identity_a = np.eye(na)
    identity_h = np.eye(nh)
    zpa = z[np.ix_(hidden, active)]
    zpp = z[np.ix_(hidden, hidden)] + terminations[..., None] * identity_h
    passive = -np.linalg.solve(zpp, np.broadcast_to(zpa, (count, nh, na)))
    reduced = z[np.ix_(active, active)] + z[np.ix_(active, hidden)] @ passive
    admittance = np.linalg.solve(reduced + identity_a, np.broadcast_to(identity_a, reduced.shape))
    wave = identity_a - 2 * admittance
    transform = np.empty((count, model.ports, na), complex)
    transform[:, active] = admittance
    transform[:, hidden] = passive @ admittance
    first = transform.transpose(0, 2, 1).reshape(-1, model.ports) @ dz.reshape(model.ports, -1)
    first = first.reshape(count, na, model.ports, m).transpose(0, 3, 1, 2)
    sensitivity = 2 * (first @ transform[:, None]).transpose(0, 2, 3, 1)
    return wave, sensitivity


def _times(seconds):
    return {
        "median": float(np.median(seconds)),
        "min": float(np.min(seconds)),
        "max": float(np.max(seconds)),
    }


def _system_description():
    properties = {"platform": platform.platform(), "processor": platform.processor()}
    if platform.system() == "Darwin":
        for key in ("hw.model", "hw.ncpu", "machdep.cpu.brand_string"):
            properties[key] = subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    return properties


def _single_thread_policy():
    numpy_blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
    scipy_blas = scipy.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
    policy = {"numpy_blas": numpy_blas, "scipy_blas": scipy_blas, "thread_pools": threadpool_info()}
    if "accelerate" in (str(numpy_blas).lower(), str(scipy_blas).lower()):
        accelerate = CDLL(find_library("Accelerate"))
        try:
            get, set_ = accelerate.BLASGetThreading, accelerate.BLASSetThreading
        except AttributeError:
            policy["accelerate_threading"] = "environment limit; SDK query unavailable"
        else:
            get.argtypes, get.restype = [], c_uint
            set_.argtypes, set_.restype = [c_uint], c_int
            if set_(1) != 0 or get() != 1:
                raise RuntimeError("could not select Accelerate's single-thread mode")
            policy["accelerate_threading"] = "BLAS_THREADING_SINGLE_THREADED (confirmed by BLASGetThreading)"
    if any(pool["num_threads"] != 1 for pool in policy["thread_pools"]):
        raise RuntimeError("benchmark found a loaded numerical thread pool with more than one thread")
    return policy


def _metrics(model, x, active, gamma, terms):
    raw_z, _ = model.forward(x, audit=True)
    native = model.last_audit
    direct_w, direct_j, audits = independent_volume(model, x, active, terms, audit=True)
    cached_w, cached_j = cached_wave(model, x, active, gamma)
    schur_w, schur_j = cached_schur(model, x, active, terms)
    rng = np.random.default_rng(306)
    direction = rng.normal(size=x.shape)
    step = 3e-5
    indices = np.unique([0, len(terms) // 2, len(terms) - 1])
    plus, _, _ = independent_volume(model, x + step * direction, active, terms[indices], jac=False)
    minus, _, _ = independent_volume(model, x - step * direction, active, terms[indices], jac=False)
    finite_difference = (plus - minus) / (2 * step)
    return {
        "bare_audit": native,
        "bare_wave_spectral_norm": float(np.linalg.norm(z_to_s(raw_z)[0], 2)),
        "loaded_volume_residual_max": max(a["relative_state_residual"] for a in audits),
        "loaded_volume_reciprocity_max": max(a["relative_reciprocity_error"] for a in audits),
        "loaded_resistance_minimum": min(a["minimum_resistance_normalized_50ohm"] for a in audits),
        "loaded_wave_spectral_norm_max": max(float(np.linalg.norm(w, 2)) for w in direct_w),
        "wave_lft_vs_volume_wave_relative": _parity(cached_w, direct_w),
        "wave_lft_vs_volume_wave_max_abs": float(np.max(np.abs(cached_w - direct_w))),
        "wave_lft_vs_volume_jac_relative": _parity(cached_j, direct_j),
        "impedance_schur_vs_volume_wave_relative": _parity(schur_w, direct_w),
        "impedance_schur_vs_volume_jac_relative": _parity(schur_j, direct_j),
        "direct_finite_difference_relative": _parity(direct_j[indices] @ direction.ravel(), finite_difference),
        "finite_difference_step": step,
        "finite_difference_code_indices_zero_based": indices.tolist(),
    }


def _count(model, active, budget, arm):
    if arm == ARMS[0]:
        return budget, budget * len(active), 0
    return 1, model.ports, budget


def _measure(model, x, active, gamma, terms, repetitions, layout_index):
    methods = {
        ARMS[0]: lambda: independent_volume(model, x, active, terms),
        ARMS[1]: lambda: cached_wave(model, x, active, gamma),
        ARMS[2]: lambda: cached_schur(model, x, active, terms),
    }
    # Each mode is independently warmed on the complete code list, and all
    # six mirrored orders are used once at the default repetition count.
    for method in methods.values():
        method()
    orders = tuple(permutations(ARMS))
    raw = {arm: [] for arm in ARMS}
    execution_order = []
    for repetition in range(repetitions):
        order = orders[(layout_index + repetition) % len(orders)]
        execution_order.append(order)
        for arm in order:
            wall, cpu = perf_counter(), process_time()
            value = methods[arm]()
            cpu_seconds, wall_seconds = process_time() - cpu, perf_counter() - wall
            if value[0].shape != (len(gamma), len(active), len(active)):
                raise AssertionError("timed method returned an incomplete wave tensor")
            if value[1].shape != (*value[0].shape, x.size):
                raise AssertionError("timed method returned an incomplete tangent tensor")
            raw[arm].append({"wall": wall_seconds, "cpu": cpu_seconds})
    return raw, execution_order


def benchmark(repetitions, load_source):
    built = {}
    records = []
    meta = {
        "system": _system_description(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "requested_blas_environment": {key: os.environ[key] for key in THREAD_VARIABLES},
        "blas_policy": _single_thread_policy(),
        "repetitions_per_combination": repetitions,
        "frequency_over_center": 1.,
        "load_source": load_source,
        "loads": (
            "design.loads, 3.5 ohm switch with zero added reflection attenuation"
            if load_source == "study" else
            [[float(g.real), float(g.imag)] for g in FALLBACK_GAMMA]
        ),
        "codes": {},
        "raw": {},
        "audits": {},
        "fixture_build": built,
        "timing_scope": (
            "Begins with the fixed public material vector and warmed fixture; "
            "ends when all K complex active waves and full material Jacobians are returned. "
            "One untimed full warm-up per method each combination. "
            "Code generation, Gamma to termination conversion, fixture construction, "
            "audit, material generation and I/O excluded and described separately."
        ),
        "development_material": (
            "Two deterministic smooth bumps plus a 0.08 full-ROI pedestal; "
            "same box-coordinate formula and material in every arm and budget, no blind truth."
        ),
    }
    for kind, layouts in LAYOUTS.items():
        build_wall, build_cpu = perf_counter(), process_time()
        model = build(kind)
        built[kind] = {
            "wall_seconds": perf_counter() - build_wall,
            "cpu_seconds": process_time() - build_cpu,
            "material_shape": model.shape,
            "physical_ports": model.ports,
            "discretization": model.discretization,
        }
        x = development_material(model)
        for layout_index, active in enumerate(layouts):
            active = np.asarray(active)
            codes, gamma = load_codes(np.arange(model.ports), active, load_source)
            terms = gamma_to_z(gamma)
            case = f"{kind}_p{len(active)}"
            meta["codes"][case] = {
                "active_zero_based": active.tolist(),
                "codes": codes.tolist(),
                "gamma_by_code": [[
                    [float(gamma[np.where(codes[:, col] == symbol)[0][0], col].real),
                     float(gamma[np.where(codes[:, col] == symbol)[0][0], col].imag)]
                    for symbol in range(3)
                ] for col in range(codes.shape[1])],
            }
            for budget_index, budget in enumerate(BUDGETS):
                case_key = f"{case}_k{budget}"
                raw, order = _measure(model, x, active, gamma[:budget], terms[:budget],
                                      repetitions, layout_index + budget_index)
                meta["raw"][case_key] = {"method_order": order, "repeats": raw}
                for arm, elapsed in raw.items():
                    factorizations, rhs, algebraic = _count(model, active, budget, arm)
                    row = {
                        "fixture": kind, "physical_ports": model.ports, "active_ports": len(active),
                        "material_cells": x.size, "patterns": budget, "method": arm, "repeats": repetitions,
                        "volume_factorizations": factorizations, "volume_rhs": rhs,
                        "patterns_reduced_by_port_algebra": algebraic,
                    }
                    for metric in ("wall", "cpu"):
                        for summary, t in _times([e[metric] for e in elapsed]).items():
                            row[f"{metric}_{summary}_seconds"] = t
                    records.append(row)
                print(f"{case_key} " + " ".join(
                    f"{name}={np.median([r['wall'] for r in raw[name]]):.6f}s" for name in ARMS
                ), flush=True)
            # The longest nested sequence covers each shorter benchmark budget.
            meta["audits"][case] = _metrics(model, x, active, gamma, terms)
    return records, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "evidence")
    parser.add_argument("--repetitions", type=int, default=6)
    parser.add_argument("--load-source", choices=("study", "fixed"), default="study")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        records, metadata = benchmark(args.repetitions, args.load_source)
    with (args.output / "timing.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    (args.output / "timing_meta.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
