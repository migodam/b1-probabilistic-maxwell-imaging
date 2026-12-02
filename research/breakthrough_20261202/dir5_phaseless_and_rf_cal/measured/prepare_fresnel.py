"""Prepare phase-restricted Fresnel packs and reserved original complex fields."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from scipy.special import hankel1
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = next(parent for parent in HERE.parents if (parent / "research/experiment_handbook").is_dir())
RAW_DIR = ROOT / "research/delegated/a2_literature/data"
DIRS = {"2001": "2001_iop_17_6_301", "2005": "2005_iop_21_6_S09"}
PAPERS = {
    "2001": "https://doi.org/10.1088/0266-5611/17/6/301",
    "2005": "https://doi.org/10.1088/0266-5611/21/6/S09",
}
TRACK3 = ROOT / ".artifacts/hc_cie_parallel_20261129/track3_reciprocity_subspace"
ARCHIVED_R8 = ROOT / "research/delegated/max_struct_r1/r8_worktree"
C0 = 299_792_458.0
MULTIFREQ = tuple(range(2, 9))
LAYOUT = "txrx180"


@dataclass(frozen=True)
class Specimen:
    year: str
    member: str
    width: float
    source_count: int
    anchor_ghz: int

    @property
    def identifier(self) -> str:
        return f"fresnel_{self.year}_{self.member}"

    @property
    def radii(self) -> tuple[float, float]:
        return (0.72, 0.76) if self.year == "2001" else (1.67, 1.67)

    @property
    def receiver_count(self) -> int:
        return 72 if self.year == "2001" else 360


SPECIMENS = (
    Specimen("2001", "dielTM_dec8f", .16, 36, 2),
    Specimen("2001", "twodielTM_8f", .16, 36, 2),
    Specimen("2005", "FoamDielIntTM", .20, 8, 6),
    Specimen("2005", "FoamDielExtTM", .20, 8, 6),
    Specimen("2005", "FoamTwinDielTM", .20, 18, 8),
)


def source_file(specimen: Specimen, raw: Path) -> Path:
    return raw / DIRS[specimen.year] / f"{specimen.member}.exp"


def raw_rows(path: Path) -> np.ndarray:
    rows = np.loadtxt(path, comments="#")
    if rows.ndim != 2 or rows.shape[1] != 7 or not np.all(np.isfinite(rows)):
        raise ValueError(f"Invalid seven-column Fresnel archive member {path}.")
    if not np.all(rows[:, :2] == rows[:, :2].astype(int)):
        raise ValueError(f"Noninteger port key in {path}.")
    if len(np.unique(rows[:, :3], axis=0)) != len(rows):
        raise ValueError(f"Duplicate archive row key in {path}.")
    return rows


def geometry(specimen: Specimen):
    src_degrees = np.arange(specimen.source_count) * (360 // specimen.source_count)
    rx_degrees = np.arange(specimen.receiver_count) * (360 // specimen.receiver_count)
    source_angles, receiver_angles = np.deg2rad(src_degrees), np.deg2rad(rx_degrees)
    source_radius, receiver_radius = specimen.radii
    sources = source_radius * np.c_[np.cos(source_angles), np.sin(source_angles)]
    receivers = receiver_radius * np.c_[np.cos(receiver_angles), np.sin(receiver_angles)]
    return src_degrees, rx_degrees, sources, receivers


def grid_centres(n: int, width: float) -> np.ndarray:
    axis = (np.arange(n) + 0.5) * width / n - width / 2
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    return np.c_[xx.ravel(), yy.ravel()]


def field_matrices(rows, frequency, source_degrees, receiver_degrees):
    subset = rows[rows[:, 2] == frequency]
    ns, nr = len(source_degrees), len(receiver_degrees)
    s, r = subset[:, :2].T.astype(int) - 1
    if np.any((s < 0) | (s >= ns) | (r < 0) | (r >= nr)):
        raise ValueError(f"Port out of fixed geometry at {frequency:g} GHz.")
    total = np.full((nr, ns), np.nan + 1j * np.nan)
    empty = total.copy()
    total[r, s] = subset[:, 3] + 1j * subset[:, 4]
    empty[r, s] = subset[:, 5] + 1j * subset[:, 6]
    relative = (receiver_degrees[:, None] - source_degrees[None, :]) % 360
    acquired = (60 <= relative) & (relative <= 300)
    if not (len(subset) == acquired.sum()
            and np.array_equal(np.isfinite(total), acquired)
            and np.array_equal(np.isfinite(empty), acquired)):
        raise ValueError(f"Source-specific acquisition mask disagrees at {frequency:g} GHz.")
    return total, empty, acquired


def save_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".pending").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    path.with_suffix(".pending").replace(path)


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def analytic_blank(empty_magnitude, sources, receivers, centers, k):
    """Construct a phase-free acquisition model from blank magnitudes and geometry."""
    distance = np.linalg.norm(receivers[:, None] - sources[None, :], axis=2)
    noncoincident = distance > 1e-12
    safe_distance = np.where(noncoincident, distance, 1.)
    g_ports = .25j * hankel1(0, k * safe_distance)
    g_pixels = .25j * hankel1(0, k * np.linalg.norm(centers[:, None] - sources[None, :], axis=2))
    cos_relative = (receivers @ sources.T) / (np.linalg.norm(receivers, axis=1)[:, None]
                                            * np.linalg.norm(sources, axis=1)[None, :])
    near_forward = (cos_relative <= -np.cos(np.pi / 6) + 1e-12) & np.isfinite(empty_magnitude)
    amp_ratio = np.where(near_forward, empty_magnitude / abs(g_ports), np.nan)
    fit_mask = np.zeros_like(near_forward)
    validation_mask = np.zeros_like(near_forward)
    for si in range(len(sources)):
        available = np.flatnonzero(near_forward[:, si])
        fit_mask[available[np.arange(len(available)) % 3 != 0], si] = True
        validation_mask[available[np.arange(len(available)) % 3 == 0], si] = True
    gains = np.nanmedian(np.where(fit_mask, amp_ratio, np.nan), axis=0)
    model_magnitude = abs(g_ports) * gains[None, :]
    delta = np.where(validation_mask, model_magnitude - empty_magnitude, 0)
    baseline = np.where(validation_mask, empty_magnitude, 0)
    amplitude_validation = np.linalg.norm(delta, axis=0) / np.linalg.norm(baseline, axis=0)
    offset = empty_magnitude * g_ports / abs(g_ports)
    return g_pixels * gains[None, :], offset, g_ports, fit_mask, amplitude_validation


def model_and_split(specimen, rows, frequency, n, adapter, historic, offline):
    source_angle, receive_angle, sources, receivers = geometry(specimen)
    raw_total, raw_empty, acquired = field_matrices(rows, frequency, source_angle, receive_angle)
    k = 2 * np.pi * frequency * 1e9 / C0
    centers = grid_centres(n, specimen.width)
    h = specimen.width / n
    with np.errstate(divide="ignore", invalid="ignore"):
        incident_r8, calibration, _ = adapter.incident_fit(raw_empty.conj(), sources, receivers, centers, k)
    incident, offset, g_ports, amplitude_fit_mask, amplitude_validation = analytic_blank(
        abs(raw_empty), sources, receivers, centers, k
    )
    # A unit-modulus gauge from the independent blank scan for offline display and scoring.
    # No measured phase flows back into either strict amplitude-only pack.
    with np.errstate(invalid="ignore", divide="ignore"):
        blank_unit_residual = (raw_empty.conj() / abs(raw_empty)) * (g_ports.conj() / abs(g_ports))
    gauge_sum = np.where(amplitude_fit_mask, blank_unit_residual, 0).sum(axis=0)
    if np.any(abs(gauge_sum) < 1e-14):
        raise ArithmeticError("Undefined offline blank phase gauge.")
    gauge = gauge_sum / abs(gauge_sum)
    receiver_map = adapter.operators(centers, sources, receivers, h, k, dense=False)["S"]

    rx_identity, tx_identity, orbit, _ = historic.port_identities(sources, receivers)
    train, hold_tx, hold_rx, held_sources, audit = historic.split(
        LAYOUT, acquired, rx_identity, tx_identity, orbit, receive_angle
    )
    if not (np.isfinite(incident).all() and np.isfinite(receiver_map).all()):
        raise ArithmeticError(f"Fresnel operator is nonfinite for {specimen.identifier} {frequency} GHz.")
    total = raw_total.conj()
    empty = raw_empty.conj()
    scattered = (raw_total - raw_empty).conj()

    tx_selected = np.flatnonzero(~held_sources)
    masked_train = train.T
    online_common = dict(
        k=np.asarray(k), n=np.asarray(n), side=np.asarray(specimen.width),
        incident=incident, G_sensor=receiver_map,
        train=masked_train, source_id=np.arange(1, len(sources) + 1),
        receiver_id=np.arange(1, len(receivers) + 1),
        frequency_GHz=np.asarray(frequency),
    )

    def restrict(field):
        return np.where(masked_train, field.T, 0)

    training_offset = restrict(offset)
    training_total = restrict(total)
    training_scattered = restrict(scattered)
    total_power = abs(training_total)**2
    scattered_power = abs(training_scattered)**2
    arms = {
        "total": dict(offset=training_offset, power=total_power),
        "scattered": dict(offset=np.zeros_like(training_offset), power=scattered_power),
        "total_blank_coherent": dict(incident=incident_r8, offset=restrict(empty), power=total_power),
        "scattered_blank_coherent": dict(incident=incident_r8, offset=np.zeros_like(training_offset),
                                          power=scattered_power),
        "coherent": dict(offset=np.zeros_like(training_offset), power=scattered_power,
                         coherent=training_scattered * gauge.conj()[:, None]),
    }
    empty_by_relative_angle = []
    for s in range(specimen.source_count):
        valid_receivers = np.flatnonzero(acquired[:, s])
        order = np.argsort((receive_angle[valid_receivers] - source_angle[s]) % 360)
        empty_by_relative_angle.append(raw_empty[valid_receivers[order], s])
    empty_by_relative_angle = np.stack(empty_by_relative_angle)
    reference_repeat_linf = float(np.max(abs(empty_by_relative_angle - empty_by_relative_angle[0])))
    observation_id = f"fresnel_{specimen.year}/{specimen.member}/raw/{frequency}GHz"
    offline_path = offline / specimen.identifier / f"{frequency:02d}GHz.npz"
    save_npz(
        offline_path,
        source_id=np.arange(1, len(sources) + 1),
        receiver_id=np.arange(1, len(receivers) + 1),
        sources=sources, receivers=receivers, centers=centers,
        total_vna=raw_total.T, empty_vna=raw_empty.T,
        scattered=scattered.T, incident=incident, incident_r8=incident_r8,
        strict_offset=offset.T, offline_blank_phase_gauge=gauge,
        acquired=acquired.T, train=train.T, hold_tx=hold_tx.T, hold_rx=hold_rx.T,
        orbit=orbit.T, source_degrees=source_angle, receiver_degrees=receive_angle,
        n=n, side=specimen.width, k=k, frequency_GHz=frequency,
    )
    record = dict(
        observation_id=observation_id, frequency_GHz=frequency, raw_rows=int(acquired.sum()),
        train_source_ids=(tx_selected + 1).tolist(),
        held_source_ids=(np.flatnonzero(held_sources) + 1).tolist(),
        phase_free_blank_amplitude_validation_median=float(np.median(amplitude_validation)),
        empty_fit_validation_median=float(np.median([r["validation_relative"] for r in calibration])),
        cylindrical_empty_validation_median=float(np.median([r["cylindrical_validation_relative"]
                                                             for r in calibration])),
        empty_reference_repeat_linf=reference_repeat_linf,
        empty_calibration=calibration,
        **audit,
    )
    comparison_path = TRACK3 / "data/measured/eval" / f"{specimen.identifier}_{frequency}GHz__{LAYOUT}.npz"
    if comparison_path.is_file():
        with np.load(comparison_path, allow_pickle=False) as saved:
            expected = ((saved["mask_tx"], hold_tx), (saved["mask_rx"], hold_rx),
                        (saved["acquired_mask"], acquired))
            if not all(np.array_equal(left, right) for left, right in expected):
                raise ValueError(f"Historical holdout split drifted at {observation_id}.")
        record["historical_mask_equal"] = True
    return online_common, arms, record


def inventory(raw: Path):
    result = {}
    for year, folder in DIRS.items():
        rows = []
        for member in sorted((raw / folder).iterdir()):
            if member.suffix.lower() != ".exp":
                continue
            data = raw_rows(member)
            headers = [line[1:].strip() for line in member.read_text("latin-1").splitlines()
                       if line.startswith("#")]
            frequencies, counts = np.unique(data[:, 2], return_counts=True)
            rows.append(dict(member=member.name, bytes=member.stat().st_size, frequencies_GHz=frequencies.tolist(),
                             rows_per_frequency=counts.tolist(), headers=headers))
        result[year] = dict(paper=PAPERS[year], members=rows,
                            mat_members=[p.name for p in sorted((raw / folder).glob("*.mat"))])
    return result


def prepare(args, adapter, historic):
    start_wall, start_cpu = perf_counter(), process_time()
    online, offline = args.output / "online", args.output / "offline"
    archive = inventory(args.raw)
    all_records = []
    packs = []
    for specimen in SPECIMENS:
        path = source_file(specimen, args.raw)
        rows = raw_rows(path)
        observations = {}
        for frequency in MULTIFREQ:
            observations[frequency] = model_and_split(specimen, rows, frequency, args.grid, adapter, historic, offline)
        for name, frequencies in ((f"{specimen.anchor_ghz}GHz", (specimen.anchor_ghz,)),
                                  ("2to8GHz_joint", MULTIFREQ)):
            for arm in ("total", "scattered", "total_blank_coherent", "scattered_blank_coherent", "coherent"):
                obs_id = f"{specimen.identifier}__{name}__{arm}"
                domain = (
                    "coherent_ceiling" if arm == "coherent" else
                    "blank_calibration_sensitivity" if arm.endswith("_blank_coherent")
                    else "amplitude_only"
                )
                observation_meta = dict(
                    obs_id=obs_id, object_id=specimen.identifier, arm=arm, domain=domain,
                    schedule=name, frequencies_GHz=list(frequencies), split=LAYOUT,
                    provenance=PAPERS[specimen.year], shared_one_real_material=True,
                    blank_calibration=("analytic phase and independent blank magnitude only"
                                       if domain == "amplitude_only" else
                                       "analytic geometry, training object field in blank-only per-source phase gauge"
                                       if domain == "coherent_ceiling" else
                                       "R8 degree-two fit using complex independent blank"),
                )
                payload = dict(obs_id=np.asarray(obs_id), meta=np.asarray(json.dumps(observation_meta)))
                for i, freq in enumerate(frequencies):
                    common, arms, _ = observations[freq]
                    payload.update({f"f{i}_{key}": value for key, value in (common | arms[arm]).items()})
                path = online / domain / f"{obs_id}.npz"
                save_npz(path, **payload)
                packs.append(dict(**observation_meta, path=str(path.relative_to(args.output))))
        all_records.append(dict(object_id=specimen.identifier, raw_member=source_file(specimen, args.raw).name,
                                inverse_grid=args.grid, inverse_width_m=specimen.width,
                                frequencies=[record for _, _, record in observations.values()]))
        print(specimen.identifier, "prepared", flush=True)
    manifest = dict(
        acquisition=archive, records=all_records, packs=packs,
        statements={
            "historic_split": "HC-CIE Track 3 prepare_measured.py; bundled three unchanged split functions for public replay",
            "points": "5 exposed physical configurations, not 35 independent targets",
            "input": "Native Fresnel VNA fields; exact ASCII decimals preserved in offline complex128 arrays",
            "whole_object_power": "P=abs(V_object)^2",
            "scattered_power": "P=abs(V_object-V_empty)^2; subtracts VNA voltages before dropping phase",
            "phase_convention": "Conjugate both raw fields for exp(-iωt) outgoing Hankel-1 model",
            "strict_calibration": "Analytic cylindrical phase; median blank-only magnitude gain fitted in near-forward ±30°",
            "alternative_calibration": "R8 degree-two cylindrical multipoles from complex target-absent near-forward readings",
            "offline_phase_gauge": "Frozen per-source unit phasor from analytic-vs-recorded blank only, no target calibration",
            "split": "HC-CIE Track 3 txrx180, physical coordinate-reciprocity orbit exclusion",
            "frequency": "One shared real contrast map has a separate full-wave state at each measured GHz",
        },
        wall_seconds=perf_counter()-start_wall, cpu_seconds=process_time()-start_cpu,
    )
    save_json(args.output / "MANIFEST.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--grid", type=int, default=24)
    args = parser.parse_args()
    sys.path[:0] = [str(TRACK3), str(ARCHIVED_R8), str(ROOT)]
    if (TRACK3 / "prepare_measured.py").is_file():
        import prepare_measured as historic
    else:
        import fresnel_historical_split as historic
    from research.research_max_struct_r8.src import fresnel_adapter as adapter

    with threadpool_limits(1):
        prepare(args, adapter, historic)


if __name__ == "__main__":
    main()
