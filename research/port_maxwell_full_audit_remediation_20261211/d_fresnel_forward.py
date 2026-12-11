"""Recompute unarchived Fresnel PP predictions from sealed 24³ materials.

The old inverse solver is not rerun. The readout uses the same dyadic stencil,
ports and standard gain with an independent CPU state solve and FP64 audit.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.fft import fftn, ifftn
from scipy.linalg import lu_factor, lu_solve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / ".artifacts/port_maxwell_gpu_fresnel_20261207"
OUTPUT = ROOT / ".artifacts" / HERE.name / "d_fresnel_forward"
sys.path.insert(0, str(HERE.parent / "port_maxwell_gpu_fresnel_20261207/refine"))

from batched_vie import bicgstab_rows, restarted_gmres
from fresnel_dbim import Calibration, FresnelPorts, StateSolution, contrast_at, wave_number
from fresnel_geometry_score import nominal_fraction
from fresnel_nominal_audit import CPUState as SupportPreconditionedCPUState
from kernel3 import Kernel3


class AuditedCpuState:
    """Diagonal right-preconditioned state solve, audited in the original equation."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.symbol64 = np.ascontiguousarray(kernel.hat.transpose(3, 0, 1, 2))
        self.symbol32 = self.symbol64.astype(np.complex64)
        self.counts = {"fp32": 0, "fp64": 0, "preconditioner_fp64": 0, "dense_order": 0}

    def green(self, rows):
        n, p = self.kernel.n, self.kernel.pad
        self.counts["fp64" if rows.dtype == np.complex128 else "fp32"] += len(rows)
        symbol = self.symbol64 if rows.dtype == np.complex128 else self.symbol32
        spectrum = fftn(rows.reshape(-1, 3, n, n, n), s=(p,) * 3, axes=(-3, -2, -1))
        gx, gy, gz = spectrum.transpose(1, 0, 2, 3, 4)
        gxx, gxy, gxz, gyy, gyz, gzz = symbol
        result = np.empty_like(spectrum)
        result[:, 0] = gxx * gx + gxy * gy + gxz * gz
        result[:, 1] = gxy * gx + gyy * gy + gyz * gz
        result[:, 2] = gxz * gx + gyz * gy + gzz * gz
        return ifftn(result, axes=(-3, -2, -1))[:, :, :n, :n, :n].reshape(len(rows), -1)

    def solve(self, contrast, incident, *, mode_ids):
        n = self.kernel.n
        material64 = contrast.astype(np.complex128).ravel()
        material64 = np.tile(material64, 3)
        diagonal64 = 1 / (1 - material64 * self.kernel.self_term)
        material32 = material64.astype(np.complex64)
        diagonal32 = diagonal64.astype(np.complex64)
        incoming = incident.reshape(len(mode_ids), -1).astype(np.complex128)
        rhs = incoming * material64
        scale = np.maximum(np.linalg.norm(rhs, axis=1), 1e-30)
        currents, totals, errors = [], [], []

        def preconditioned32(rows):
            current = rows * diagonal32
            return current - material32 * self.green(current)

        def preconditioned64(rows):
            current = rows * diagonal64
            return current - material64 * self.green(current)

        for start in range(0, len(rhs), 4):
            pos = slice(start, start + 4)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                sol = bicgstab_rows(np, preconditioned32, rhs[pos].astype(np.complex64),
                                    max_steps=80, rtol=1e-6)
            current = (sol * diagonal32).astype(np.complex128)
            current[~np.all(np.isfinite(current), axis=1)] = 0
            field = self.green(current)
            defect = rhs[pos] - current + material64 * field
            residual = np.linalg.norm(defect, axis=1) / scale[pos]
            failed = (~np.isfinite(residual)) | (residual > 3e-6)
            if np.any(failed):
                correction, _ = restarted_gmres(
                    np, preconditioned64, np.where(np.isfinite(defect[failed]), defect[failed], 0),
                    restart=28, max_steps=112, rtol=2e-4,
                )
                current[failed] += correction * diagonal64
                field[failed] = self.green(current[failed])
                residual = np.linalg.norm(rhs[pos] - current + material64 * field, axis=1) / scale[pos]
            if np.any(~np.isfinite(residual)) or np.max(residual) > 1e-5:
                raise ArithmeticError(f"Independent FP64 residual {np.max(residual):.3g}")
            currents.append(current)
            totals.append(incoming[pos] + field)
            errors.append(residual)
        state_shape = (-1, 3, n, n, n)
        return StateSolution(np.concatenate(currents).reshape(state_shape),
                             np.concatenate(totals).reshape(state_shape), np.concatenate(errors))


class CylinderState(AuditedCpuState):
    """Reuse paired horizontal mirrors of the *known* cylinder for nominal replay."""

    def __init__(self, kernel, *, use_support):
        super().__init__(kernel)
        self.use_support = use_support

    def solve(self, contrast, incident, *, mode_ids):
        for axis in (0, 1):
            assert np.allclose(contrast, np.flip(contrast, axis=axis), rtol=0, atol=1e-14)
        azimuths = [mode[1] for mode in mode_ids]
        canonical = []
        for azimuth in azimuths:
            in_upper_half = min(azimuth, 360 - azimuth)
            canonical.append(min(in_upper_half, 180 - in_upper_half))
        representatives = sorted(set(canonical))
        index = [azimuths.index(angle) for angle in representatives]
        representative_ids = [mode_ids[j] for j in index]

        def support_solve():
            recovery = SupportPreconditionedCPUState(self.kernel, use_support=True)
            result = recovery.solve(contrast, incident[index], mode_ids=representative_ids)
            self.counts["fp64"] += recovery.mvp
            self.counts["preconditioner_fp64"] += recovery.bulk
            return result

        if self.use_support:
            base = support_solve()
        else:
            try:
                base = super().solve(contrast, incident[index], mode_ids=representative_ids)
            except ArithmeticError:
                base = support_solve()

        def reflect(vector, azimuth):
            transformed = vector.copy()
            if 90 < azimuth < 270:
                transformed = np.flip(transformed, axis=1)
                transformed[0] *= -1
            if azimuth > 180:
                transformed = np.flip(transformed, axis=2)
                transformed[1] *= -1
            return transformed

        currents, totals = [], []
        for j, (azimuth, source) in enumerate(zip(azimuths, canonical, strict=True)):
            i = representatives.index(source)
            assert np.allclose(reflect(incident[index[i]], azimuth), incident[j], rtol=1e-9, atol=1e-11)
            currents.append(reflect(base.current[i], azimuth))
            totals.append(reflect(base.total[i], azimuth))
        currents = np.array(currents)
        n = self.kernel.n
        rows = currents.reshape(len(mode_ids), -1)
        chi = np.tile(contrast.ravel(), 3)
        rhs = incident.reshape(len(mode_ids), -1) * chi
        error = [np.linalg.norm(rhs[batch] - rows[batch] + chi * self.green(rows[batch]), axis=1)
                 for start in range(0, len(mode_ids), 4) for batch in (slice(start, start + 4),)]
        relative = np.concatenate(error) / np.linalg.norm(rhs, axis=1)
        assert currents.shape == (len(mode_ids), 3, n, n, n)
        return StateSolution(currents, np.array(totals), relative)


class DirectSupportState(AuditedCpuState):
    """Factor the VIE on its exact current support, then check the full original grid."""

    def solve(self, contrast, incident, *, mode_ids):
        n, p = self.kernel.n, self.kernel.pad
        support = contrast.ravel() != 0
        coordinates = np.argwhere(contrast != 0)
        m = len(coordinates)
        self.counts["dense_order"] = 3 * m
        spatial = ifftn(self.kernel.hat, axes=(0, 1, 2))
        matrix = np.empty((3 * m, 3 * m), dtype=np.complex64, order="F")
        components = ((0, 1, 2), (1, 3, 4), (2, 4, 5))
        contrast_support = contrast.ravel()[support, None]
        for start in range(0, m, 96):
            stop = min(start + 96, m)
            displacement = (coordinates[:, None, :] - coordinates[None, start:stop, :]) % p
            values = spatial[tuple(np.moveaxis(displacement, -1, 0))]
            for component_row in range(3):
                for component_column in range(3):
                    offset = components[component_row][component_column]
                    matrix[component_row::3, 3 * start + component_column:3 * stop:3] = (
                        -contrast_support * values[..., offset]
                    )
        matrix[np.diag_indices(3 * m)] += 1
        factor = lu_factor(matrix, overwrite_a=True, check_finite=False)
        incoming = incident.reshape(len(mode_ids), -1)
        chi = np.tile(contrast.ravel(), 3)
        rhs = incoming * chi

        def solve_compact(rows):
            compact = rows.reshape(len(rows), 3, -1)[:, :, support].transpose(0, 2, 1)
            compact = compact.reshape(len(rows), 3 * m).T.astype(np.complex64, order="F")
            coefficients = lu_solve(factor, compact, overwrite_b=True, check_finite=False)
            embedded = np.zeros((len(rows), 3, n**3), dtype=np.complex128)
            embedded[:, :, support] = coefficients.T.reshape(len(rows), m, 3).transpose(0, 2, 1)
            return embedded.reshape(len(rows), -1)

        def full_green(rows):
            return np.concatenate([self.green(rows[i:i + 4]) for i in range(0, len(rows), 4)])

        current = solve_compact(rhs)
        field = full_green(current)
        defect = rhs - current + chi * field
        scale = np.linalg.norm(rhs, axis=1)
        for _ in range(3):
            relative = np.linalg.norm(defect, axis=1) / scale
            if np.all(relative < 1e-7):
                break
            current += solve_compact(defect)
            field = full_green(current)
            defect = rhs - current + chi * field
        relative = np.linalg.norm(defect, axis=1) / scale
        state_shape = (-1, 3, n, n, n)
        return StateSolution(current.reshape(state_shape), (incoming + field).reshape(state_shape), relative)


@lru_cache(maxsize=2)
def kernel_for(n, width_mm, frequency):
    return Kernel3(n, side=width_mm / 1000, k=wave_number(frequency))


def jobs_for_case(case, root, selected_frequency, held_tone):
    view, target, arm = case.split("/")
    online = root / "online_verified" / view
    keyword = "predict_keys" if held_tone is not None else "fit"
    with np.load(online / f"{target}_{keyword}.npz", allow_pickle=False) as packet:
        keys = packet["keys"]
    if held_tone is not None:
        keys = keys[(keys[:, 0] == held_tone) & (keys[:, 4] == 1)]
    for frequency in np.unique(keys[:, 0]):
        if selected_frequency is not None and frequency != selected_frequency:
            continue
        selected = keys[keys[:, 0] == frequency]
        yield (root, view, target, arm, int(frequency), selected, held_tone is not None)


def replay(job):
    root, view, target, arm, frequency, keys, held = job
    filename = f"held_TP_{frequency}.npz" if held else f"{frequency}.npz"
    outfile = OUTPUT / view / target / arm / filename
    if outfile.exists():
        return str(outfile)
    tick = perf_counter()
    calibration = Calibration.load(root / "online_verified" / view / "calibration.json")
    colab = root / "colab_t4"
    nominal = arm.startswith("nominal_")
    if nominal:
        _, full_grid, orientation, placement = arm.split("_")
        n, width = int(full_grid) // 2, 80
        offset = 36.75 if placement == "shifted" else 0.
        variant = "chaumet_y_axis" if orientation == "y" else "figure"
        contrast = np.asarray(2.05 * nominal_fraction("Cylinder", n, width, variant), dtype=complex)
    else:
        if arm.startswith("pose_"):
            folder = colab / f"cylinder_{arm}" / view / target / "dbim_continuation"
        else:
            folder = colab / "fresnel_verified_sealed" / view / target / arm
        metadata = json.loads((folder / "sealed_receipt.json").read_text())
        n, width = metadata["n"], metadata["width_mm"]
        offset = metadata.get("center_z_mm", 0.)
        with np.load(folder / "material.npz", allow_pickle=False) as packet:
            contrast = contrast_at(packet["material"].astype(np.float64), frequency)
    geometry = calibration.geometry(n, width / 1000, center_z_m=offset / 1000)
    if held:
        co_polarized = keys.copy()
        co_polarized[:, 4] = 0
        queried_keys = np.concatenate((keys, co_polarized))
    else:
        queried_keys = keys
    ports = FresnelPorts(geometry, queried_keys, np, np.complex128)
    state = None
    if np.any(contrast):
        kernel = kernel_for(n, width, frequency)
        if nominal:
            state = CylinderState(kernel, use_support=frequency >= 6000)
        elif arm == "pose_resolved_bootstrap" and frequency >= 6000:
            state = DirectSupportState(kernel)
        else:
            state = AuditedCpuState(kernel)
    result = ports.physical(contrast, state)
    wave = result.waveform[:len(keys)]
    paired_pp = result.waveform[len(keys):] if held else None
    prediction = calibration.by_frequency[frequency].map_wave(wave, keys[:, 4], paired_pp)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    with outfile.with_suffix(".part").open("wb") as stream:
        np.savez_compressed(
            stream, keys=keys, waveform=prediction, original_residual=result.residual_max,
            wall_seconds=perf_counter() - tick, mvp32=state.counts["fp32"] if state else 0,
            mvp64=state.counts["fp64"] if state else 0,
            preconditioner_mvp64=state.counts["preconditioner_fp64"] if state else 0,
            dense_support_order=state.counts["dense_order"] if state else 0,
        )
    outfile.with_suffix(".part").replace(outfile)
    return str(outfile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", type=Path, default=OLD)
    parser.add_argument("--case", nargs="+")
    parser.add_argument("--frequency", type=int)
    parser.add_argument("--held-tone", type=int, choices=(5250, 7500, 7750, 8000))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--nominal", action="store_true")
    args = parser.parse_args()
    if args.held_tone is not None and (not args.case or args.nominal or args.frequency):
        parser.error("A held TP audit requires explicit archived cases and a separate held tone")
    cases = args.case
    if cases is None and args.nominal:
        cases = [f"iop_processed/target-02/nominal_{grid}_{axis}_{pose}"
                 for grid in (24, 48) for axis in ("x", "y") for pose in ("centered", "shifted")]
    elif cases is None:
        cases = [f"{view}/{target}/{arm}"
                 for arm in ("cie", "chaumet", "dbim", "dbim_continuation", "dbim_plain",
                             "pose_air", "pose_radial_grid", "pose_resolved_bootstrap")
                 for view in ("iop_processed", "raw_difference")
                 for target in ("target-01", "target-02", "target-03")
                 if ((args.origin / "colab_t4" / "fresnel_verified_sealed" / view / target / arm).is_dir()
                     or (arm.startswith("pose_") and view == "iop_processed" and target == "target-02"))]
    jobs = [job for case in cases for job in jobs_for_case(case, args.origin, args.frequency, args.held_tone)
            if not args.nominal or job[4] in (4000, 5000, 6000, 7250)]
    if args.nominal:
        jobs.sort(key=lambda job: (job[4], job[3]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = [pool.submit(replay, job) for job in jobs]
        failed = 0
        for job, outcome in zip(jobs, outcomes, strict=True):
            try:
                print(outcome.result(), flush=True)
            except Exception as error:
                failed += 1
                print(f"ERROR {job[1:5]}: {error}", flush=True)
    if failed:
        raise SystemExit(f"{failed} forward replay jobs failed; successful tones were preserved")


if __name__ == "__main__":
    main()
