"""Freeze calibrated 2D TM measured inputs and disjoint reciprocal-orbit holdouts."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter, process_time
import warnings
from zipfile import ZipFile

import numpy as np
from scipy.special import hankel1
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SIDE = 32
C0 = 299792458.0
COLOCATION_TOL_METERS = 1e-8


@dataclass(frozen=True)
class Observation:
    acquisition: str
    target: str
    frequency: float
    width: float
    n_sources: int
    n_receivers: int
    n_received: int
    source_radius: float
    receiver_radius: float

    @property
    def object_id(self):
        return f"{self.acquisition}/{self.target.removesuffix('TM') if self.acquisition == 'fresnel_2005' else self.target}"

    @property
    def observation_id(self):
        if self.acquisition.startswith("fresnel"):
            return f"{self.acquisition}/{self.target}/raw/{self.frequency:g}GHz"
        return f"{self.acquisition}/{self.target}/{self.frequency:g}GHz"

    @property
    def name(self):
        return f"{self.acquisition}_{self.target}_{self.frequency:g}GHz"


OBSERVATIONS = (
    Observation("fresnel_2005", "FoamTwinDielTM", 8, .20, 18, 360, 241, 1.67, 1.67),
    Observation("fresnel_2005", "FoamDielIntTM", 6, .20, 8, 360, 241, 1.67, 1.67),
    Observation("fresnel_2005", "FoamDielExtTM", 6, .20, 8, 360, 241, 1.67, 1.67),
    Observation("fresnel_2001", "dielTM_dec8f", 2, .16, 36, 72, 49, .72, .76),
    Observation("manitoba_eigor2010", "polyethylene_e", 3.5, .14, 24, 24, 23, .144, .144),
    Observation("manitoba_eigor2010", "nylon_large", 3.5, .14, 24, 24, 23, .144, .144),
)
LAYOUTS = ("rx180", "txrx180")


def grid_geometry(observation):
    dx = observation.width / SIDE
    axis = (np.arange(SIDE) + .5) * dx - observation.width / 2
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    centers = np.c_[xx.ravel(), yy.ravel()]
    source_degrees = np.arange(observation.n_sources) * (360 // observation.n_sources)
    receiver_degrees = np.arange(observation.n_receivers) * (360 // observation.n_receivers)
    source_angle = np.deg2rad(source_degrees)
    receiver_angle = np.deg2rad(receiver_degrees)
    sources = observation.source_radius * np.c_[np.cos(source_angle), np.sin(source_angle)]
    receivers = observation.receiver_radius * np.c_[np.cos(receiver_angle), np.sin(receiver_angle)]
    k = 2 * np.pi * observation.frequency * 1e9 / C0
    return dx, k, centers, source_degrees, receiver_degrees, sources, receivers


def check_acquisition(observation, mask, source_degrees, receiver_degrees):
    expected_shape = (observation.n_receivers, observation.n_sources)
    relative_degrees = (receiver_degrees[:, None] - source_degrees[None, :]) % 360
    if observation.acquisition == "fresnel_2005":
        expected = (relative_degrees >= 60) & (relative_degrees <= 300)
    elif observation.acquisition == "fresnel_2001":
        expected = (relative_degrees >= 60) & (relative_degrees <= 300)
    else:
        expected = relative_degrees != 0
    if (mask.shape != expected_shape or not np.array_equal(mask, expected)
            or not np.all(mask.sum(axis=0) == observation.n_received)):
        raise ValueError(f"Unexpected acquisition layout for {observation.observation_id}.")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def display_path(path, root):
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def fresnel_input(observation, path, adapter, geometry, root):
    dx, k, centers, source_degrees, receiver_degrees, sources, receivers = geometry
    rows, y_full, empty_full = adapter.load_file(path, observation.frequency)
    source_ids = np.unique(rows[:, 0]).astype(int)
    if not np.array_equal(source_ids, np.arange(1, observation.n_sources + 1)):
        raise ValueError(f"Unexpected raw source IDs in {path}.")
    y = y_full[:, source_ids - 1]
    empty = empty_full[:, source_ids - 1]
    mask = np.isfinite(y)
    check_acquisition(observation, mask, source_degrees, receiver_degrees)
    if not np.array_equal(mask, np.isfinite(empty)):
        raise ValueError(f"Empty field acquisition keys differ for {path}.")
    # The archived basis visits co-located Rx slots even though those entries never
    # participate in a fit, a retained validation channel, or an observed port.
    with np.errstate(divide="ignore", invalid="ignore"):
        E, empty_diagnostics, _ = adapter.incident_fit(empty, sources, receivers, centers, k)
    if not np.isfinite(E).all():
        raise ArithmeticError(f"Nonfinite in-ROI incident continuation for {path}.")
    S = adapter.operators(centers, sources, receivers, dx, k, dense=False)["S"]
    raw = path.read_bytes()
    headers = [row[1:].strip() for row in raw.decode("latin-1").splitlines() if row.startswith("#")]
    metadata = dict(
        raw_file=display_path(path, root), raw_sha256=sha256(raw), raw_header=headers,
        raw_field_convention="conjugated total minus target-absent field",
        receive_units="raw conjugated complex receiver units",
        calibration="R8 order-2 source-centered outgoing multipole, sourcewise near-forward empty-only fit",
        empty_calibration_per_source=empty_diagnostics,
        empty_held_relative_median=float(np.median([row["validation_relative"] for row in empty_diagnostics])),
        empty_cylindrical_held_relative_median=float(np.median([
            row["cylindrical_validation_relative"] for row in empty_diagnostics])),
        scaled_scatter_equals_raw=True,
    )
    return E, S, y, y, mask, metadata


def manitoba_input(observation, path, adapter, geometry, root):
    _, k, _, source_degrees, receiver_degrees, _, _ = geometry
    fi = int(np.flatnonzero(adapter.FREQUENCIES == observation.frequency).item())
    fields, members = {}, {}
    targets = (observation.target, "empty_first", "empty_last", "cal_metal_3p5in", "held_metal_2in")
    with ZipFile(path) as archive:
        for target in targets:
            name = adapter.FILE_MAP[target]
            values, stamp = adapter.load_file(archive, name)
            fields[target] = values[fi]
            members[target] = dict(member=name, acquisition_stamp=stamp, sha256=sha256(archive.read(name)))
    old_k, _, S, E = adapter.operator(observation.frequency, SIDE)
    if not np.isclose(old_k, k, rtol=1e-14):
        raise ValueError("Manitoba reference uses a distinct background wavenumber.")
    empty = fields["empty_first"]
    raw_y = fields[observation.target] - empty
    mask = np.isfinite(raw_y)
    check_acquisition(observation, mask, source_degrees, receiver_degrees)
    analytic_pec = adapter.pec_scattered(k, .04445)
    cal_delta = fields["cal_metal_3p5in"] - empty
    if not np.all(abs(cal_delta[mask]) > 0):
        raise ArithmeticError("Zero reference metal scattering field on an acquired port.")
    gain = np.full_like(raw_y, np.nan + 1j * np.nan)
    gain[mask] = analytic_pec[mask] / cal_delta[mask]
    analytic_held_pec = adapter.pec_scattered(k, .0254)

    y = gain * raw_y
    empty_drift = (gain * (fields["empty_last"] - empty))[mask]
    held_response = (gain * (fields["held_metal_2in"] - empty))[mask]
    held_defect = held_response - analytic_held_pec[mask]
    metadata = dict(
        raw_file=display_path(path, root), raw_sha256=sha256(path.read_bytes()), archive_members=members,
        raw_field_convention="conjugated dielectric S21 minus EMPTY1",
        receive_units="per-port PEC-calibrated complex scalar field units",
        calibration="analytic centered PEC radius .04445m / conjugated (3.5-inch metal - EMPTY1)",
        calibration_gain_abs_quantiles=np.quantile(abs(gain[mask]), [0, .25, .5, .75, 1]).tolist(),
        calibrated_empty_repeat_drift_l2=float(np.linalg.norm(empty_drift)),
        calibrated_2inch_pec_validation_l2=float(np.linalg.norm(held_defect)),
        calibrated_2inch_pec_validation_relative=float(np.linalg.norm(held_defect) / np.linalg.norm(held_response)),
        scaled_scatter_equals_raw=False,
    )
    return E, S, raw_y, y, mask, metadata


def port_identities(sources, receivers):
    """Equal coordinate keys, independent of nominal Tx/Rx index and role."""
    points, ids = [], []
    for coordinate in np.vstack((receivers, sources)):
        if len(points):
            matches = np.flatnonzero(np.linalg.norm(np.array(points) - coordinate, axis=1) <= COLOCATION_TOL_METERS)
        else:
            matches = np.array([], dtype=int)
        if len(matches) > 1:
            raise ValueError("An antenna coordinate has ambiguous aliases.")
        if not len(matches):
            points.append(coordinate)
            ids.append(len(points) - 1)
        else:
            ids.append(int(matches[0]))
    identities = np.array(ids, dtype=np.int32)
    rx_ids, tx_ids = identities[:len(receivers)], identities[len(receivers):]
    if len(np.unique(rx_ids)) != len(receivers) or len(np.unique(tx_ids)) != len(sources):
        raise ValueError("Duplicated same-role coordinate in source or receiver geometry.")
    low = np.minimum(rx_ids[:, None], tx_ids[None, :])
    high = np.maximum(rx_ids[:, None], tx_ids[None, :])
    orbit = low * len(points) + high
    return rx_ids, tx_ids, orbit, len(points)


def take_unseen_orbits(candidates, orbit, used_orbits):
    selected = np.zeros_like(candidates)
    for rx, tx in zip(*np.nonzero(candidates), strict=True):
        orbit_id = int(orbit[rx, tx])
        if orbit_id not in used_orbits:
            selected[rx, tx] = True
            used_orbits.add(orbit_id)
    return selected


def split(layout, acquired, rx_identity, tx_identity, orbit, receiver_degrees):
    tx_held = np.zeros(len(tx_identity), dtype=bool)
    if layout == "txrx180":
        tx_held[::4] = True
    train_receivers = (receiver_degrees < 180) & ~np.isin(rx_identity, tx_identity[tx_held])
    train = acquired & train_receivers[:, None] & ~tx_held[None, :]
    rx_candidates = acquired & (receiver_degrees >= 180)[:, None] & ~tx_held[None, :]
    tx_candidates = acquired & tx_held[None, :]
    train_orbits = set(orbit[train])
    reserved_orbits = train_orbits.copy()
    # Keep both train orientations when genuinely acquired. Score one deterministic
    # orientation per orbit, prioritizing unobserved Tx then unobserved Rx.
    mask_tx = take_unseen_orbits(tx_candidates, orbit, reserved_orbits)
    mask_rx = take_unseen_orbits(rx_candidates, orbit, reserved_orbits)
    rx_orbits, tx_orbits = set(orbit[mask_rx]), set(orbit[mask_tx])
    if (len(rx_orbits) != mask_rx.sum() or len(tx_orbits) != mask_tx.sum()
            or rx_orbits & tx_orbits or train_orbits & (rx_orbits | tx_orbits)
            or np.any((train | mask_rx | mask_tx) & ~acquired)
            or not np.array_equal(train.any(axis=0), ~tx_held)
            or np.any(train.any(axis=1) & mask_rx.any(axis=1))
            or not mask_rx.any() or (np.any(tx_held) and not np.array_equal(mask_tx.any(axis=0), tx_held))):
        raise ValueError(f"Non-disjoint or empty training and evaluation groups: {layout}")
    return train, mask_tx, mask_rx, tx_held, dict(
        train_orbits=len(train_orbits), hold_rx_orbits=len(rx_orbits), hold_tx_orbits=len(tx_orbits),
        train_directed=int(train.sum()), hold_rx_directed=int(mask_rx.sum()), hold_tx_directed=int(mask_tx.sum()),
        hold_rx_candidates=int(rx_candidates.sum()), hold_tx_candidates=int(tx_candidates.sum()),
        raw_unused_directed=int((acquired & ~(train | mask_tx | mask_rx)).sum()),
        train_rx_count=int(train.any(axis=1).sum()), hold_rx_receiver_count=int(mask_rx.any(axis=1).sum()),
        rx_receiving_at_held_tx_excluded=int((np.isin(rx_identity, tx_identity[tx_held]) & (receiver_degrees < 180)).sum()),
        rx_masks_per_source_unique=int(len(np.unique(train[:, ~tx_held], axis=1).T)),
    )


def reciprocal_pairs(mask, orbit):
    first = {}
    pairs = []
    for pair in zip(*np.nonzero(mask), strict=True):
        key = int(orbit[pair])
        if key in first:
            pairs.append((*first.pop(key), *pair))
        else:
            first[key] = pair
    return np.asarray(pairs, dtype=np.int32).reshape(-1, 4)


def relative_antisymmetry(data, pairs):
    """Frobenius norm of (M-M.T)/2 divided by M on paired ports."""
    if not len(pairs):
        return None
    r1, s1, r2, s2 = pairs.T
    forward, reverse = data[r1, s1], data[r2, s2]
    denominator = np.sqrt(np.linalg.norm(forward) ** 2 + np.linalg.norm(reverse) ** 2)
    return float(np.linalg.norm(forward - reverse) / (np.sqrt(2) * denominator)) if denominator else None


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pending")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def write_split(observation, layout, geometry, fields, output):
    dx, k, centers, source_degrees, receiver_degrees, sources, receivers = geometry
    E, S, raw, Y, acquired, provenance = fields
    if not np.isfinite(E).all() or not np.isfinite(S).all() or not np.array_equal(np.isfinite(Y), acquired):
        raise ValueError(f"Invalid calibrated data for {observation.observation_id}.")
    rx_identity, tx_identity, orbit, n_positions = port_identities(sources, receivers)
    train, mask_tx, mask_rx, held_tx, split_audit = split(
        layout, acquired, rx_identity, tx_identity, orbit, receiver_degrees)
    train_tx = ~held_tx
    train_pairs = reciprocal_pairs(train[:, train_tx], orbit[:, train_tx])
    all_pairs = reciprocal_pairs(acquired, orbit)
    train_diagnostics = dict(
        pairs=int(len(train_pairs)),
        raw_relative_antisymmetry=relative_antisymmetry(raw[:, train_tx], train_pairs),
        scaled_relative_antisymmetry=relative_antisymmetry(Y[:, train_tx], train_pairs),
        model_born_unit_contrast_relative_antisymmetry=relative_antisymmetry(S @ E[:, train_tx], train_pairs),
    )
    case = f"{observation.name}__{layout}"
    source_ids = np.arange(1, len(sources) + 1, dtype=np.int32)
    receiver_ids = np.arange(1, len(receivers) + 1, dtype=np.int32)
    meta = dict(
        case=case, object_id=observation.object_id, observation_id=observation.observation_id,
        acquisition=observation.acquisition, observation=observation.target, geometry=layout,
        frequency_GHz=observation.frequency, side=SIDE, width_m=observation.width,
        dx_m=dx, k_per_m=k, n_sources=int(train_tx.sum()), n_sources_acquired=len(sources),
        n_receivers=len(receivers), n_common_positions=int(np.isin(tx_identity, rx_identity).sum()),
        n_unique_positions=n_positions, roi_bounds_m=[-observation.width/2, observation.width/2]*2,
        source_radius_m=observation.source_radius, receiver_radius_m=observation.receiver_radius,
        train_source_ids=source_ids[train_tx].tolist(), held_source_ids=source_ids[held_tx].tolist(),
        diagonal_omitted_for_colocated_acquisitions=True,
        scalar_model="2D scalar TM equal-area disk quadrature, homogeneous air, outgoing Hankel H1",
        exposure="public measured object and historically exposed cohort; this is a retrospective port holdout",
        held_target_scattering_in_calibration=False, split=split_audit,
        training_reciprocity=train_diagnostics, calibration=provenance["calibration"],
        source_position_unit="m", receive_units=provenance["receive_units"],
    )
    eval_mask = mask_tx | mask_rx
    common = dict(S=S, kdx=np.array(complex(k * dx)), shape=np.array((SIDE, SIDE)),
                  centers=centers, receiver_xy_m=receivers, receiver_ids=receiver_ids,
                  receiver_degrees=receiver_degrees, rx_identity=rx_identity)
    train_path = output / "train" / f"{case}.npz"
    eval_path = output / "eval" / f"{case}.npz"
    save_npz(
        train_path, **common, E=E[:, train_tx],
        Y=np.where(train[:, train_tx], Y[:, train_tx], 0), mask=train[:, train_tx],
        meta=np.array(json.dumps(meta, allow_nan=False)), source_ids=source_ids[train_tx],
        source_xy_m=sources[train_tx], source_degrees=source_degrees[train_tx],
        tx_identity=tx_identity[train_tx], orbit=orbit[:, train_tx], reciprocal_pairs=train_pairs,
    )
    eval_meta = dict(meta, n_sources=len(sources))
    save_npz(
        eval_path, **common, E=E, Y=np.where(eval_mask, Y, 0), Y_raw=np.where(eval_mask, raw, 0),
        mask=eval_mask, mask_rx=mask_rx, mask_tx=mask_tx, acquired_mask=acquired,
        meta=np.array(json.dumps(eval_meta, allow_nan=False)), source_ids=source_ids,
        source_xy_m=sources, source_degrees=source_degrees, tx_identity=tx_identity,
        orbit=orbit, train_source_ids=source_ids[train_tx], all_acquired_reciprocal_pairs=all_pairs,
    )
    return dict(
        **meta, input_provenance=provenance,
        acquisition_rows=int(acquired.sum()), acquired_channels_per_source=acquired.sum(axis=0).tolist(),
        acquired_reciprocity=dict(
            pairs=int(len(all_pairs)),
            raw_relative_antisymmetry=relative_antisymmetry(raw, all_pairs),
            scaled_relative_antisymmetry=relative_antisymmetry(Y, all_pairs),
            model_born_unit_contrast_relative_antisymmetry=relative_antisymmetry(S @ E, all_pairs),
        ),
        split_sha256=sha256(np.stack((train, mask_tx, mask_rx)).tobytes()),
        train_npz_sha256=sha256(train_path.read_bytes()), eval_npz_sha256=sha256(eval_path.read_bytes()),
    )


def main(args):
    # Use the existing archived operators. The namespace is intentionally shared
    # by the R8 worktree and the top-level chamber study.
    root = args.repo_root.resolve()
    r8 = root / "research/delegated/max_struct_r1/r8_worktree"
    sys.path[:0] = [str(r8), str(root)]
    from research.research_max_struct_r8.src import fresnel_adapter
    from research.z_alg_optical_inertia.validation.manitoba import physical as manitoba_adapter

    raw_dirs = {
        "fresnel_2005": args.fresnel_2005_dir or root / "research/delegated/a2_literature/data/2005_iop_21_6_S09",
        "fresnel_2001": args.fresnel_2001_dir or root / "research/delegated/a2_literature/data/2001_iop_17_6_301",
    }
    manitoba = args.manitoba_zip or root / ".artifacts/z_alg_validation/manitoba/Tomographic_Dataset_1.zip"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    start_wall, start_cpu = perf_counter(), process_time()
    records, failures = [], []
    for observation in OBSERVATIONS:
        observed_wall, observed_cpu = perf_counter(), process_time()
        try:
            geometry = grid_geometry(observation)
            with warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter("always")
                if observation.acquisition in raw_dirs:
                    source = raw_dirs[observation.acquisition] / f"{observation.target}.exp"
                    fields = fresnel_input(observation, source.resolve(), fresnel_adapter, geometry, root)
                else:
                    fields = manitoba_input(observation, manitoba.resolve(), manitoba_adapter, geometry, root)
                for layout in LAYOUTS:
                    record = write_split(observation, layout, geometry, fields, output)
                    records.append(record)
            elapsed = dict(wall_seconds=perf_counter()-observed_wall,
                           cpu_seconds=process_time()-observed_cpu,
                           warnings=[str(item.message) for item in messages])
            for record in records[-len(LAYOUTS):]:
                record["shared_observation_preparation"] = elapsed
        except (OSError, ValueError, RuntimeError, ArithmeticError) as error:
            failures.append(dict(observation_id=observation.observation_id,
                                 error_type=type(error).__name__, message=str(error),
                                 wall_seconds=perf_counter()-observed_wall,
                                 cpu_seconds=process_time()-observed_cpu))
    audit = dict(
        implementation_sha256=sha256(Path(__file__).read_bytes()), expected_cases=len(OBSERVATIONS)*len(LAYOUTS),
        cases=records, failures=failures, side=SIDE, coordinate_tolerance_m=COLOCATION_TOL_METERS,
        solver_threads=1, wall_seconds=perf_counter()-start_wall, cpu_seconds=process_time()-start_cpu,
    )
    pending = output / "PREPARATION_AUDIT.pending"
    pending.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    pending.replace(output / "PREPARATION_AUDIT.json")
    for row in records:
        counts = row["split"]
        print(row["case"], "raw", row["acquisition_rows"], "train", counts["train_directed"],
              "rx", counts["hold_rx_directed"], "tx", counts["hold_tx_directed"], flush=True)
    if failures:
        for row in failures:
            print(row, file=sys.stderr)
        raise SystemExit("Measured preparation incomplete. See PREPARATION_AUDIT.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=HERE / "data/measured")
    parser.add_argument("--fresnel-2005-dir", type=Path)
    parser.add_argument("--fresnel-2001-dir", type=Path)
    parser.add_argument("--manitoba-zip", type=Path)
    with threadpool_limits(1):
        main(parser.parse_args())
