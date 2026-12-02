"""Measure independent original-frequency return from routed current perturbations.

The sealed Air+PR material is held fixed. For a current forcing Q, the data
terms are S Q and S [(I-DG)^-1-I] Q. The latter is obtained from an independent
physical solve with fictitious incident fields G Q, rather than a derivative
or the auxiliary CIE state. Only training ports enter the diagnostic.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits

from data import DATA, load_online, path_safe_id
from engine import EngineSettings, TrainingObservation, _Physical, _Timer, _WallLimit
from physics_contract import VolumeGreen, dense_block, independent_currents
from router import fourier_mask, from_fourier, propagation_modes, receiver_space, to_fourier
from run_campaign import atomic_record, guarded_worker
from samplers import source_groups


HERE = Path(__file__).resolve().parent
RECEIPT_ARM = "air_pr_reset"
RANDOM_SEEDS = (15373, 15374, 15375, 15376)
MAX_EXACT_GROUPS = 1


def _cohort(row):
    if row["measured"]:
        if row["condition"] == "native_sources_new_receiver_fold":
            return True, "fresnel_original_six"
        return False, "measured_partition_not_native_six"
    if row.get("aperture_deg") == 180:
        return True, "synthetic_180"
    return False, "synthetic_aperture_not_180"


def _field(result, arrays, key):
    if key not in result:
        raise ValueError(f"Sealed receipt is missing {key}")
    return arrays[result[key]["array"]]


def sealed_checkpoint(observation_id, receipt_root):
    directory = receipt_root / path_safe_id(observation_id)
    receipt = directory / f"{RECEIPT_ARM}.json"
    archive = directory / f"{RECEIPT_ARM}.npz"
    if not receipt.is_file():
        return {"status": "missing_receipt"}, None
    record = json.loads(receipt.read_text())
    if record.get("status") != "sealed":
        return {"status": "main_not_sealed", "main_status": record.get("status"),
                "main_error": record.get("error")}, None
    if not archive.is_file():
        return {"status": "missing_sealed_arrays"}, None

    result = record["result"]
    with np.load(archive, allow_pickle=False) as arrays:
        steps = _field(result, arrays, "candidate_steps")
        elapsed = _field(result, arrays, "candidate_wall")
        residuals = _field(result, arrays, "candidate_rel_sse")
        if not (len(steps) == len(elapsed) == len(residuals)):
            raise ValueError("Inconsistent sealed checkpoint counts")
        materials = _field(result, arrays, "candidate_m")
        predictions = _field(result, arrays, "candidate_data")
        considered = np.flatnonzero((elapsed <= record["budget_s"]) & np.isfinite(residuals))
        updates = considered[steps[considered] > 0]
        requested = EngineSettings().pr_reset_stride
        if updates.size:
            # Prefer the first periodic AP opportunity; ties favor earlier steps.
            chosen = min(updates, key=lambda index: (abs(steps[index] - requested), steps[index],
                                                      elapsed[index]))
            selection = "exact_first_reset" if steps[chosen] == requested else "nearest_paid_update"
        elif considered.size:
            chosen = considered[np.argmin(residuals[considered])]
            selection = "selected_no_paid_positive_step"
        else:
            return {"status": "no_within_budget_checkpoint"}, None
        step = int(steps[chosen])
        schedule = [event for event in result["history"]
                    if event["event"] == "current_stage" and event["step"] <= step]
        settings = EngineSettings()
        stage = schedule[-1] if schedule else {"stage": 0, "fourier_radius": settings.fourier_radii[0]}
        evidence = dict(status="sealed_checkpoint", step=step, candidate_index=int(chosen),
                        stage=stage["stage"], fourier_radius=stage["fourier_radius"],
                        wall_s=float(elapsed[chosen]), train_relative_sse=float(residuals[chosen]),
                        selection=selection, main_stop=result["stop"],
                        available_steps=steps[considered].tolist(), source_receipt=str(receipt.relative_to(receipt_root)))
        return evidence, (materials[chosen], predictions[chosen],
                          arrays["training_row_indices"], arrays["training_col_indices"])


def _stage_space(base, receive, frequency_mask, shape):
    embedded = from_fourier(to_fourier(base, shape, frequency_mask), shape, frequency_mask)
    return linalg.orth(receive.weak(embedded), rcond=1e-6)


def _rms(matrix):
    return float(np.linalg.norm(matrix) / np.sqrt(matrix.shape[1]))


def _projection_alignment(operator, residual):
    norm = np.linalg.norm(residual)
    span = linalg.orth(operator, rcond=1e-10)
    return dict(return_observable_rank=span.shape[1],
                residual_fraction_in_return_span=float(np.linalg.norm(span.conj().T @ residual) / norm)
                if norm else None,
                residual_coupling=float(np.linalg.norm(operator.conj().T @ residual) / norm)
                if norm else None)


def _metrics(S, modal_basis, propagation, reradiated, residual, name):
    direct = S @ modal_basis
    scattered = S @ reradiated
    total = direct + scattered

    # Secondary normalization tests whether gains persist per unit internal field.
    _, singular, vh = linalg.svd(propagation, full_matrices=False, check_finite=False)
    keep = singular > (1e-10 * singular[0]) if singular.size else np.zeros(0, dtype=bool)
    propagation_unit = vh[keep].conj().T / singular[keep]
    transfer = scattered @ propagation_unit
    return dict(
        mode=name, rank=modal_basis.shape[1],
        direct_per_current=_rms(direct), propagation_per_current=_rms(propagation),
        rescattered_return_per_current=_rms(scattered), total_return_per_current=_rms(total),
        direct_spectral=float(np.linalg.norm(direct, ord=2)),
        propagation_spectral=float(np.linalg.norm(propagation, ord=2)),
        rescattered_return_spectral=float(np.linalg.norm(scattered, ord=2)),
        total_return_spectral=float(np.linalg.norm(total, ord=2)),
        return_per_internal_field_spectral=float(np.linalg.norm(transfer, ord=2)) if np.any(keep) else None,
        return_over_direct=_rms(scattered) / _rms(direct) if _rms(direct) else None,
        **_projection_alignment(scattered, residual),
    )


def fixed_group_return(volume, S, E, Y, prediction, m, loss, radius):
    """On one exact measured rectangle, compare the actual route with random modes."""
    settings = EngineSettings()
    mask = np.ones(Y.shape, dtype=bool)
    observation = TrainingObservation(S, E, Y, mask, volume.apply, volume.adjoint, volume.shape,
                                      bounds=(0, max(1, float(np.max(m, initial=0)))), loss=loss)
    timer = _Timer(120, None)
    physical = _Physical(observation, settings, timer)
    _, (receive,) = receiver_space(observation, settings.receiver_cutoff, timer)
    route = propagation_modes(receive, physical, settings, timer)
    frequency = fourier_mask(volume.shape, radius)
    routed = _stage_space(route, receive, frequency, volume.shape) if route.shape[1] else route
    rank = routed.shape[1]
    status = dict(spectrum=timer.history[-1], strong_receive_rank=receive.visible.shape[1],
                  raw_route_rank=route.shape[1], stage_route_rank=rank,
                  stage_fourier_columns=int(np.count_nonzero(frequency)))
    if not rank:
        return dict(status="no_effective_route", **status)

    bases = [routed]
    labels = ["routed"]
    for seed in RANDOM_SEEDS:
        random = np.random.default_rng(seed)
        shape = (volume.n, route.shape[1])
        trial = random.normal(size=shape) + 1j * random.normal(size=shape)
        stage = _stage_space(receive.weak(trial), receive, frequency, volume.shape)
        if stage.shape[1] < rank:
            return dict(status="random_rank_mismatch", seed=seed, random_rank=stage.shape[1], **status)
        bases.append(stage[:, :rank])
        labels.append(f"random_weak_{seed}")

    # Batch all probes into one independent factorization and give both arms
    # identical solve tolerances, current normalization and receiver axes.
    all_modes = np.concatenate(bases, axis=1)
    propagation = volume.apply(all_modes)
    returned, certification = independent_currents(m, propagation, volume, loss=loss)
    residual = prediction - Y
    comparison = []
    for index, (name, q) in enumerate(zip(labels, bases, strict=True)):
        columns = slice(index * rank, (index + 1) * rank)
        comparison.append(_metrics(S, q, propagation[:, columns], returned[:, columns], residual, name))
    median = {key: float(np.median([entry[key] for entry in comparison[1:]]))
              for key in ("direct_per_current", "propagation_per_current",
                          "rescattered_return_per_current", "total_return_per_current")}
    ratios = {key: comparison[0][key] / value if value > 0 else None
              for key, value in median.items()}
    return dict(status="complete", **status, comparison=comparison, random_median=median,
                routed_over_random_median=ratios, independent_solve=certification,
                residual_norm=float(np.linalg.norm(residual)))


def audit_observation(row, receipt_root, data_root):
    started = perf_counter()
    identifier = row["observation_id"]
    evidence, arrays = sealed_checkpoint(identifier, receipt_root)
    if arrays is None:
        return dict(status=evidence["status"], checkpoint=evidence)
    m, expected, receiver_indices, source_indices = arrays
    block = load_online(identifier, data_root)
    ix = np.ix_(receiver_indices, source_indices)
    y, mask = block["Y"][ix], block["mask"][ix]
    if expected.shape != y.shape or np.any(expected[~mask] != 0):
        raise ValueError("Sealed checkpoint field failed its training-view check")
    loss = float(block["loss"])
    volume = VolumeGreen(block["kernel0"], block["shape"])
    if m.shape != (volume.n,) or not np.isfinite(m).all() or np.min(m) < block["lower"] or np.max(m) > block["upper"]:
        raise ValueError("Sealed checkpoint material failed the frozen box check")
    replayed_sse = float(np.linalg.norm(expected - y) ** 2 / max(np.linalg.norm(y) ** 2, np.finfo(float).tiny))
    if not np.isclose(replayed_sse, evidence["train_relative_sse"], rtol=1e-8, atol=1e-12):
        raise ValueError("Sealed checkpoint score failed a training-data replay")
    receiver = block["S"][receiver_indices]
    incident = block["B"][:, source_indices]
    groups = sorted(source_groups(mask), key=lambda g: (-len(g[0]) * len(g[1]),
                                                        -len(g[1]), tuple(g[1]), tuple(g[0])))
    selected_rows, selected_cols = groups[0]
    selected = np.ix_(selected_rows, selected_cols)
    result = fixed_group_return(volume, receiver[selected_rows], incident[:, selected_cols],
                                y[selected], expected[selected], m, loss, evidence["fourier_radius"])
    count = len(selected_rows) * len(selected_cols)
    result.update(checkpoint=evidence, elapsed_wall_s=perf_counter() - started,
                  material_active_pixels=int(np.count_nonzero(m)), known_fixed_loss=loss,
                  largest_group=dict(rank_by_observed_pairs=1, receivers=len(selected_rows),
                                     sources=len(selected_cols), pairs=count,
                                     source_ids=block["source_ids"][source_indices[selected_cols]].tolist(),
                                     receiver_ids=block["receiver_ids"][receiver_indices[selected_rows]].tolist()),
                  group_count=len(groups), group_pairs=[len(rows) * len(cols) for rows, cols in groups],
                  total_training_pairs=int(mask.sum()), coverage_fraction=float(count / mask.sum()))
    return result


def audited_case(row, receipt_root, data_root):
    with threadpool_limits(limits=1, user_api="blas"):
        return audit_observation(row, receipt_root, data_root)


def self_test():
    rng = np.random.default_rng(98831)
    shape = (6, 6)
    kernel = rng.normal(size=(11, 11)) * 0.012 + 1j * rng.normal(size=(11, 11)) * 0.006
    volume = VolumeGreen(kernel, shape)
    S = rng.normal(size=(7, volume.n)) * 0.05 + 1j * rng.normal(size=(7, volume.n)) * 0.05
    E = np.exp(1j * rng.random((volume.n, 5)))
    y = S @ E
    m = np.ones(volume.n) * 0.5
    m[:8] = 0
    with threadpool_limits(limits=1, user_api="blas"):
        witness = fixed_group_return(volume, S, E, y, 0.8 * y, m, 0.05, 3)
        assert witness["status"] == "complete"
        assert len(witness["comparison"]) == 1 + len(RANDOM_SEEDS)
        assert all(item["rank"] == witness["stage_route_rank"] for item in witness["comparison"])
        q = rng.normal(size=(volume.n, 4)) + 1j * rng.normal(size=(volume.n, 4))
        chi = (1 + 0.05j) * m[:, None]
        G = dense_block(volume.kernel, volume.shape, np.arange(volume.n))
        known = np.linalg.solve(np.eye(volume.n) - chi * G, q) - q
        result, _ = independent_currents(m, volume.apply(q), volume, loss=0.05)
        np.testing.assert_allclose(result, known, rtol=1e-12, atol=1e-12)
        air = fixed_group_return(volume, S, E, y, np.zeros_like(y), np.zeros(volume.n), 0.05, 3)
        assert all(item["rescattered_return_per_current"] == 0.0 for item in air["comparison"])
    print("Route return audit passed dense-identity, fair-rank and air-null tests.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--receipt-root", type=Path, default=HERE / "results/main")
    parser.add_argument("--out", type=Path, default=HERE / "results/route_return_audit.json")
    parser.add_argument("--ids", nargs="+", help="Select a predeclared subset of the eligible cohort")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    guarded_worker(args.data_root)
    manifest = args.manifest if args.manifest is not None else args.data_root / "manifest.json"
    expected = None if args.ids is None else set(args.ids)
    rows = json.loads(manifest.read_text())["observations"]
    output = dict(
        contract=dict(source_arm=RECEIPT_ARM, checkpoint_policy="Nearest paid positive step to 16; earlier wins ties. If none, select paid air.",
                      groups_policy="Largest exact receiver-mask group by channel count, then source count, then source index.",
                      max_groups=MAX_EXACT_GROUPS, random_seeds=list(RANDOM_SEEDS),
                      primary_metrics=["direct_per_current", "propagation_per_current",
                                       "rescattered_return_per_current", "total_return_per_current"],
                      interpretation="Fixed-material linear response to an artificial current, measured on training ports only."),
        included=[], excluded=[], cases={},
    )
    for row in rows:
        include, reason = _cohort(row)
        identifier = row["observation_id"]
        if include and expected is not None and identifier not in expected:
            include, reason = False, "not_requested_subset"
        field = "included" if include else "excluded"
        output[field].append(dict(observation_id=identifier, reason=reason, group=row["group"], unit=row["unit"]))
    if expected is not None and expected != {entry["observation_id"] for entry in output["included"]}:
        raise ValueError("At least one requested ID is absent or outside the predeclared cohort")
    if not output["included"]:
        raise ValueError("No observations met the route diagnostic cohort")
    table = {row["observation_id"]: row for row in rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=guarded_worker,
                             initargs=(args.data_root,)) as pool:
        jobs = {pool.submit(audited_case, table[entry["observation_id"]], args.receipt_root, args.data_root):
                entry["observation_id"] for entry in output["included"]}
        for index, future in enumerate(as_completed(jobs), 1):
            identifier = jobs[future]
            try:
                result = future.result()
            except (ArithmeticError, ValueError, OSError, RuntimeError, _WallLimit) as error:
                result = dict(status="audit_error", error=f"{type(error).__name__}: {error}")
            output["cases"][identifier] = result
            print(f"{index}/{len(output['included'])} {identifier} {result['status']}", flush=True)
            atomic_record(args.out, output)


if __name__ == "__main__":
    main()
