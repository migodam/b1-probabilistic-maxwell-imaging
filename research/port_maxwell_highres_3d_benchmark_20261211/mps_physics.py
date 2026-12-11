"""Optional Apple GPU linear solve with independent CPU complex128 certification."""

from time import perf_counter

import numpy as np
from scipy.fft import fftn, ifftn
import torch

from physics import Fixture


AXES = (-3, -2, -1)
_FUSED = None
_FUSED_SOURCE = """
#include <metal_stdlib>
using namespace metal;

inline float2 product(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

kernel void dyadic_product(
    device float2 *out, device const float2 *field, device const float2 *kernel_values,
    constant uint &vol, uint i [[thread_position_in_grid]]
) {
    uint point = i % vol;
    uint v = (i / vol) * (3 * vol) + point;
    float2 x = field[v];
    float2 y = field[v + vol];
    float2 z = field[v + 2*vol];
    float2 a00 = kernel_values[point];
    float2 a01 = kernel_values[point + vol];
    float2 a02 = kernel_values[point + 2*vol];
    float2 a11 = kernel_values[point + 3*vol];
    float2 a12 = kernel_values[point + 4*vol];
    float2 a22 = kernel_values[point + 5*vol];
    out[v] = product(a00,x) + product(a01,y) + product(a02,z);
    out[v + vol] = product(a01,x) + product(a11,y) + product(a12,z);
    out[v + 2*vol] = product(a02,x) + product(a12,y) + product(a22,z);
}
"""


class MPSFixture(Fixture):
    def __init__(self, n, freq, *, fine=False, held=False, fft_workers=1):
        global _FUSED
        started = perf_counter()
        if not torch.backends.mps.is_available():
            raise RuntimeError("PyTorch MPS is unavailable")
        super().__init__(n, freq, fine=fine, held=held, fft_workers=fft_workers)
        self._mps_full = self._tensor(self._kernel)
        self._mps_crop = None
        self._audit_kernel = None
        self._cached_matched = None
        if _FUSED is None:
            _FUSED = torch.mps.compile_shader(_FUSED_SOURCE)
        torch.mps.synchronize()
        self.ledger["mps_setup_wall_s"] = perf_counter() - started

    @staticmethod
    def _tensor(x):
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.complex64)).to("mps")

    @staticmethod
    def _dot(a, b):
        rows = a.reshape(len(a), -1)
        return (rows.conj() * b.reshape_as(rows)).sum(dim=1)

    @staticmethod
    def _norm(a):
        return torch.linalg.vector_norm(a.reshape(len(a), -1), dim=1)

    @staticmethod
    def _weight(u):
        return u.reshape(-1, 1, 1, 1, 1)

    def _gpu_green(self, fields, kernel):
        self.ledger["green_apply_calls"] += 1
        self.ledger["green_apply_rhs"] += len(fields)
        pads = kernel.shape[-3:]
        self.ledger["green_apply_padded_points"] += len(fields) * int(np.prod(pads))
        nx, ny, nz = fields.shape[-3:]
        padded = torch.zeros(fields.shape[:2] + pads, device="mps", dtype=torch.complex64)
        padded[..., :nx, :ny, :nz].copy_(fields)
        z = torch.fft.fftn(padded, dim=AXES)
        volume = int(np.prod(pads))
        result = torch.empty_like(z, memory_format=torch.contiguous_format)
        _FUSED.dyadic_product(result, z.contiguous(), kernel, volume, threads=len(z) * volume)
        field = torch.fft.ifftn(result, dim=AXES)
        memory = torch.mps.current_allocated_memory()
        self.ledger["mps_peak_live_bytes_sampled"] = max(memory, self.ledger["mps_peak_live_bytes_sampled"])
        return field[..., :nx, :ny, :nz].contiguous()

    def _mps_bicgstab(self, operator, diag, rhs, seed):
        fields = rhs * diag if seed is None else seed.clone()
        r = rhs - operator(fields)
        shadow = r.clone()
        scale = self._weight
        threshold = 3e-7 * self._norm(rhs)
        ones = torch.ones(len(rhs), device="mps", dtype=torch.complex64)
        rho, alpha, omega = ones, ones, ones
        p, v = torch.zeros_like(r), torch.zeros_like(r)

        def divide(a, b):
            return a / (b + (b.abs() < 1e-30).to(b.dtype))

        pending = self._norm(r) > threshold
        for step in range(32):
            if step % 4 == 0 and not bool(pending.any()):
                break
            self.ledger["bicg_iterations"] += 1
            rho_new = self._dot(shadow, r)
            beta = divide(rho_new, rho) * divide(alpha, omega)
            p = r + scale(beta) * (p - scale(omega) * v)
            ph = p * diag
            v = operator(ph)
            alpha = divide(rho_new, self._dot(shadow, v))
            fields += scale(pending * alpha) * ph
            s = r - scale(alpha) * v
            pending = pending & (self._norm(s) > threshold)
            sh = s * diag
            u = operator(sh)
            omega = divide(self._dot(u, s), self._dot(u, u))
            fields += scale(pending * omega) * sh
            r = scale(pending) * (s - scale(omega) * u)
            pending = pending & (self._norm(r) > threshold)
            rho = rho_new
        return fields

    def _mps_gmres(self, operator, diag, rhs, fields, norms):
        """Batched Arnoldi on MPS and tiny least-squares Hessenberg solves on CPU."""
        columns, dimension = len(rhs), rhs[0].numel()
        restart = min(52, max(22, 12_000_000 // rhs.numel()))
        for _ in range(7):
            r = rhs - operator(fields)
            beta = self._norm(r)
            if not bool((beta > 7e-7 * norms).any()):
                break
            storage = torch.empty((columns, restart + 1, dimension), device="mps", dtype=torch.complex64)
            storage_h = torch.empty_like(storage)
            hessenberg = torch.zeros((columns, restart + 1, restart), device="mps", dtype=torch.complex64)
            storage[:, 0] = r.reshape(columns, dimension) / beta[:, None].clamp_min(1e-30)
            storage_h[:, 0] = storage[:, 0].conj()
            for j in range(restart):
                self.ledger["batched_gmres_steps"] += 1
                z = storage[:, j].reshape(rhs.shape) * diag
                w = operator(z).reshape(columns, dimension, 1)
                basis = storage[:, :j + 1]
                basis_h = storage_h[:, :j + 1]
                first = basis_h @ w
                w = w - (first.transpose(1, 2) @ basis).transpose(1, 2)
                second = basis_h @ w
                w = w - (second.transpose(1, 2) @ basis).transpose(1, 2)
                hessenberg[:, :j + 1, j] = (first + second)[:, :, 0]
                length = self._norm(w)
                hessenberg[:, j + 1, j] = length
                storage[:, j + 1] = w[:, :, 0] / length[:, None].clamp_min(1e-30)
                storage_h[:, j + 1] = storage[:, j + 1].conj()
            coordinates = np.empty((columns, restart), dtype=np.complex64)
            h_host = hessenberg.cpu().numpy()
            first_entry = beta.cpu().numpy()
            for i in range(columns):
                target = np.zeros(restart + 1, dtype=np.complex128)
                target[0] = first_entry[i]
                coordinates[i] = np.linalg.lstsq(h_host[i].astype(np.complex128), target, rcond=1e-8)[0]
            dx = (self._tensor(coordinates)[:, None] @ storage[:, :-1]).reshape(rhs.shape)
            fields += dx * diag
        return fields

    def _cpu_original(self, x, source, fields, matched):
        started = perf_counter()
        shape = self.shape
        if self._audit_kernel is None:
            self._audit_kernel = fftn(self._stencil.astype(np.complex128), axes=AXES, workers=self.fft_workers)
        c = self._audit_kernel
        errors = np.empty(len(fields))
        chi = (self.alpha * x).reshape(shape)
        # The polynomial matched system is uneliminated here. Recover I/2
        # from terminal reactions and explicitly test the original field law.
        for begin in range(0, len(fields), self.batch):
            self.ledger["mps_cpu_c128_audit_batches"] += 1
            section = slice(begin, begin + self.batch)
            pol = chi * fields[section].astype(np.complex128)
            z = fftn(pol, axes=AXES, s=(self.pad,) * 3, workers=self.fft_workers)
            q = np.empty_like(z)
            q[:, 0] = c[0]*z[:, 0] + c[1]*z[:, 1] + c[2]*z[:, 2]
            q[:, 1] = c[1]*z[:, 0] + c[3]*z[:, 1] + c[4]*z[:, 2]
            q[:, 2] = c[2]*z[:, 0] + c[4]*z[:, 1] + c[5]*z[:, 2]
            g = ifftn(q, axes=AXES, overwrite_x=True, workers=self.fft_workers)
            g = g[..., :self.n, :self.n, :self.n]
            drive = source[section].astype(np.complex128)
            if matched:
                projected = pol.reshape(len(pol), -1) @ self._B128_t[:16].T
                drive = drive - self.port_factor * (
                    projected @ self._matched_basis.reshape(16, -1)
                ).reshape(drive.shape)
            errors[section] = self._norms(fields[section] - g - drive) / self._norms(drive)
        self.ledger["mps_cpu_c128_audit_wall_s"] += perf_counter() - started
        self.ledger["mps_cpu_c128_audit_rhs"] += len(fields)
        return errors

    @torch.inference_mode()
    def _field_solutions(self, x, source, initial, *, matched=False):
        started = perf_counter()
        self.ledger["mps_solve_calls"] += 1
        columns = len(source)
        self.ledger["forward_solve_rhs"] += columns
        crop, small = self._crop(x)
        if small is None:
            kernel = self._mps_full
        else:
            if self._mps_crop is None or self._mps_crop[0] is not small:
                self._mps_crop = small, self._tensor(small)
            kernel = self._mps_crop[1]
        source_gpu = self._tensor(source)
        chi = self._tensor((self.alpha * x).reshape((1, 1) + self.shape))
        port_factor = np.complex64(self.port_factor).item()
        if matched and self._cached_matched is None:
            self._cached_matched = self._tensor(self._B[:16]), self._tensor(self._matched_basis)

        def operator_for(spectrum, region):
            if not matched:
                return lambda j: self._gpu_green(j, spectrum)
            dipole, matched_basis = (v[region].reshape(16, -1).contiguous() for v in self._cached_matched)

            def operation(j):
                reaction = (j.reshape(len(j), -1) @ dipole.T @ matched_basis).reshape_as(j)
                return self._gpu_green(j, spectrum) - port_factor * reaction

            return operation

        crop_green = operator_for(kernel, crop)
        full_region = np.s_[:, :, :, :, :]
        full_green = operator_for(self._mps_full, full_region) if small is not None else crop_green
        chi_crop = chi[crop].contiguous()
        diagonal = torch.reciprocal(1 - np.complex64(self.self_term).item() * chi_crop)

        def op(fields):
            return fields - crop_green(chi_crop * fields)

        batch = min(columns, max(2, 1_300_000 // int(np.prod(kernel.shape[1:]))))
        full_batch = min(batch, max(2, 1_300_000 // (self.pad**3)))
        output = np.empty_like(source)
        for begin in range(0, columns, batch):
            section = slice(begin, begin + batch)
            indices = (section,) + crop[1:]
            rhs = source_gpu[indices].contiguous()
            seed = None if initial is None else self._tensor(initial[indices])
            fields = self._mps_bicgstab(op, diagonal, rhs, seed)
            norms = self._norm(rhs)
            residual = self._norm(op(fields) - rhs) / norms
            events = residual.cpu().numpy()
            bad = np.flatnonzero(~np.isfinite(events) | (events > 2e-6))
            if len(bad):
                self.ledger["gmres_rhs"] += len(bad)
                select = torch.from_numpy(bad).to("mps")
                keep = torch.from_numpy(np.isfinite(events[bad])).to("mps")
                guess = fields.index_select(0, select)
                selected = rhs.index_select(0, select)
                guess = torch.where(self._weight(keep), guess, selected * diagonal)
                repaired = self._mps_gmres(op, diagonal, selected, guess, norms.index_select(0, select))
                fields.index_copy_(0, select, repaired)
            if small is None:
                output[section] = fields.cpu().numpy()
                continue
            for offset in range(0, len(fields), full_batch):
                full_slice = slice(begin + offset, min(begin + offset + full_batch, section.stop))
                sub = fields[offset:offset + full_batch]
                inside = (slice(None),) + crop[1:]
                extended = torch.zeros_like(source_gpu[full_slice])
                extended[inside] = sub
                physical = source_gpu[full_slice] + full_green(chi * extended)
                physical[inside] = sub
                output[full_slice] = physical.cpu().numpy()
        torch.mps.synchronize()
        self.ledger["mps_resident_wall_s"] += perf_counter() - started
        self.ledger["mps_driver_bytes_sampled"] = max(
            self.ledger["mps_driver_bytes_sampled"], torch.mps.driver_allocated_memory()
        )
        errors = self._cpu_original(x, source, output, matched)
        self.ledger["solve_wall_s"] += perf_counter() - started
        if not np.isfinite(errors).all() or errors.max() > 3e-6:
            self.ledger["mps_cpu_fallback_calls"] += 1
            return super()._field_solutions(x, source, initial, matched=matched)
        self.ledger["original_audit_calls"] += 1
        self.ledger["original_audit_rhs"] += columns
        return output, errors


def _independent_phantom(fixture, n):
    p = fixture.points
    if n == 12:
        return .12 + 1.7 * (np.linalg.norm(p - .04, axis=1) < .35)
    q = (p - [.015, -.037, .021]) / [.25, .226, .214]
    q[:, 0] += .18 * q[:, 2]
    spheroid = q[:, 0]**2 + q[:, 1]**2 + q[:, 2]**2 < 1
    cap = (q[:, 0] + .30)**2 + (q[:, 1] - .17)**2 + (q[:, 2] - .31)**2 < .29
    return (.10 if n == 16 else 0.) + 3.4 * spheroid + (spheroid & cap)


def _benchmark():
    import argparse
    import json
    from pathlib import Path
    from platform import platform

    from physics import ACTIVE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--grids", default="12,16,32")
    args = parser.parse_args()
    result = {
        "machine": platform(), "torch": torch.__version__,
        "mps_recommended_max_bytes": torch.mps.recommended_max_memory(),
        "runs": [],
    }
    # Calibrate the GPU graph initialization before the paired repetitions.
    initial = MPSFixture(5, 3.6)
    initial.evaluate(np.full(5**3, .12))
    for n in map(int, args.grids.split(",")):
        fine = n >= 32
        freq = 3.6 if n == 12 else 4.6
        rows = [(False, True), (True, True)] if n == 12 else [(False, not fine)]
        fixtures = {}
        for name, klass in (("cpu", Fixture), ("mps", MPSFixture)):
            before = perf_counter()
            model = klass(n, freq, fine=fine, held=fine)
            fixtures[name] = model, perf_counter() - before
        for selected, jac in rows:
            pair = {}
            outputs = {}
            order = ("cpu", "mps") if n in (12, 32) and not selected else ("mps", "cpu")
            for name in order:
                model, setup_seconds = fixtures[name]
                x = _independent_phantom(model, n)
                t = perf_counter()
                s, d, cache, err = model.evaluate(x, jac, selected=ACTIVE if selected else None)
                cold_seconds = perf_counter() - t
                cold = dict(model.ledger)
                t = perf_counter()
                s1, d1, _, err1 = model.evaluate(.985 * x, jac, selected=ACTIVE if selected else None, cache=cache)
                hot_seconds = perf_counter() - t
                outputs[name] = [(s, d), (s1, d1)]
                pair[name] = {
                    "setup_seconds": setup_seconds, "cold_seconds": cold_seconds, "warm_seconds": hot_seconds,
                    "cold_residual": err, "warm_residual": err1, "cold_ledger": cold, "ledger": dict(model.ledger),
                }
                print(json.dumps({"n": n, "selected": selected, "device": name, **pair[name]}), flush=True)
            checks = []
            for (a, da), (b, db) in zip(outputs["cpu"], outputs["mps"]):
                error = {"forward_relative_error": float(np.linalg.norm(a - b) / np.linalg.norm(a))}
                if jac:
                    error["tangent_relative_error"] = float(np.linalg.norm(da - db) / np.linalg.norm(da))
                checks.append(error)
            record = {"n": n, "frequency_GHz": freq, "fine": fine, "jac": jac, "selected": selected,
                      "x_max": float(x.max()), "paired": pair, "cold_check": checks[0], "warm_check": checks[1]}
            result["runs"].append(record)
            print(json.dumps({"n": n, "checks": checks}), flush=True)
            temp = args.out.with_suffix(".tmp.json")
            temp.write_text(json.dumps(result, indent=2) + "\n")
            temp.replace(args.out)


if __name__ == "__main__":
    _benchmark()
