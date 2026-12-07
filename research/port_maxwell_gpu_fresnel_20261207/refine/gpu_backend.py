"""Shared T4 FFT backend for fixed-state benchmarking and blind Fresnel fitting."""
from collections import Counter
from time import perf_counter

import numpy as np

from batched_vie import DyadicGPU, restarted_gmres, bicgstab_rows, host_array as to_host
from block_recycle import block_gmres, refresh_recycle
from fourier_local import FourierLocal, physical_six, reference_contrast, repair_proxy_passivity
from kernel3 import Kernel3


class VectorBackend:
    def __init__(self, physical, *, width=12, block_width=4, method="fourier_recycle", plans=None,
                 cache_green=True, warm_ports=False, residual_refinement=False):
        self.physical = physical
        self.width, self.block_width = width, block_width
        self.method = method
        self.cache_green = cache_green
        self.warm_ports = warm_ports
        self.residual_refinement = residual_refinement
        self.port_cache = {}
        self.worker = DyadicGPU(physical, plans)
        self.xp = self.worker.cp
        self.recycled = None
        self.last_x = None
        self.right = None
        self.reference = None
        self.ledger = Counter()
        self.host_green = physical_six(physical)

    def rows(self, array):
        n = self.physical.n
        return array.transpose(0, 2, 3, 4, 1).reshape(len(array), 3*n**3)

    def fields(self, rows):
        n = self.physical.n
        return rows.reshape(len(rows), n, n, n, 3).transpose(0, 4, 1, 2, 3)

    def greengrid(self, field, adjoint=False):
        self.ledger["explicit_adjoint_rhs" if adjoint else "explicit_green_rhs"] += len(field)
        rows = self.rows(field)
        out = self.xp.empty_like(rows)
        for first in range(0,len(field),self.width):
            last = min(first+self.width,len(field))
            out[first:last] = self.worker.apply(rows[first:last], adjoint=adjoint)
        return self.fields(out)

    def _new_operator(self, x, b):
        cp = self.xp
        self.last_x = x.copy()
        x32 = cp.asarray(x, dtype=cp.complex64)
        def state_with_green(j):
            g = self.worker.apply(j)
            return j - x32*g,g
        self.state_with_green = state_with_green
        self.apply_state = lambda j: state_with_green(j)[0]
        if self.method in ("plain", "block", "recycle", "bicgstab"):
            self.right = lambda q: q
        elif self.method in ("jacobi", "jacobi_fast", "jacobi_bicgstab", "jacobi_recycle", "jacobi_long"):
            diagonal = cp.asarray(1 / (1-x*self.physical.self_term), dtype=cp.complex64)
            self.right = lambda q: q * diagonal
        else:
            spectral = self.host_green
            if self.method in ("passive_recycle","passive_bulk"):
                spectral, compensation = repair_proxy_passivity(spectral)
                self.ledger["passive_proxy_max_compensation"] = compensation
            settings = reference_contrast(spectral, x, self.physical.self_term)
            mu = settings.projected
            if self.method in ("fourier_adapt","passive_recycle","passive_bulk"):
                mu = self._select_reference(x, b, settings, spectral)
            operator = FourierLocal(self.worker, self.physical, x, mu, spectral)
            self.right = operator.apply
            self.reference = [float(mu.real), float(mu.imag)]
        if self.method in ("recycle", "jacobi_recycle", "fourier_recycle", "fourier_adapt", "passive_recycle") and self.recycled:
            expense = "recycle_refresh_rhs" if self.recycled.green_images is None else "recycle_refresh_rhs_saved"
            self.ledger[expense] += self.recycled.rank
            self.recycled = refresh_recycle(cp, self.apply_state, self.recycled, x32)

    def _select_reference(self, x, b, settings, spectral):
        cp = self.xp
        probe = b[:min(4,len(b))]
        best_mu, best = 0j, np.inf
        for mu in dict.fromkeys((0j, settings.projected, .5*(settings.projected + settings.mean), settings.mean)):
            try:
                pre = FourierLocal(self.worker, self.physical, x, mu, spectral)
            except np.linalg.LinAlgError:
                continue
            if pre.bulk_norm_bound > 24:
                continue
            v = self.apply_state(pre.apply(probe))
            den = cp.sum(abs(v)**2, axis=1)
            alpha = cp.sum(v.conj()*probe, axis=1) / cp.maximum(den, 1e-30)
            norm = cp.linalg.norm(probe - alpha[:, None]*v, axis=1)
            score = float(cp.mean(norm / cp.maximum(cp.linalg.norm(probe, axis=1), 1.e-30)).get())
            self.ledger["selection_state_probe_rhs"] += len(probe)
            if score < best:
                best_mu, best = mu, score
        return best_mu

    def solve_rows(self, x, f, *, max_steps=384, fallback=False, initial=None):
        cp = self.xp
        stream = cp.cuda.get_current_stream()
        xp_x = cp.asarray(x)
        b = cp.asarray(f*xp_x, dtype=cp.complex64)
        if not np.any(x):
            return cp.zeros_like(f), f, np.zeros(len(f))
        stream.synchronize()
        started = perf_counter()
        if self.last_x is None or not np.array_equal(x, self.last_x):
            self._new_operator(x, b)
        if initial is not None:
            b_initial = b
            b = b - self.apply_state(initial)
            self.ledger["warm_start_rhs"] += len(b)
        total = cp.empty_like(f)
        states = cp.zeros_like(b)
        if self.method in ("block", "recycle", "jacobi_recycle", "fourier_recycle", "fourier_adapt", "passive_recycle"):
            carry = self.method != "block"
            for first in range(0, len(b), self.block_width):
                last = min(first+self.block_width, len(b))
                self.ledger["block_groups"] += 1
                j, recycle, rec = block_gmres(
                    cp, self.apply_state, self.right, b[first:last],
                    recycle=self.recycled if carry else None, keep=6 if carry else 0,
                    restart_cols=36, max_column_mvp=max_steps*(last-first), rtol=4e-6,
                    state_with_green=self.state_with_green if self.cache_green else None)
                states[first:last] = j
                if carry:
                    self.recycled = recycle
                self.ledger["block_arnoldi_rhs"] += rec["preconditioner_rhs"]
        else:
            def a(v):
                return self.apply_state(self.right(v))
            for first in range(0,len(b),self.width):
                last = min(first+self.width,len(b))
                if self.method in ("bicgstab", "jacobi_bicgstab"):
                    z=bicgstab_rows(cp,a,b[first:last],max_steps=max_steps//2,rtol=4e-6)
                else:
                    z, _ = restarted_gmres(cp,a,b[first:last],restart=64 if self.method=="jacobi_long" else 32,
                                           max_steps=max_steps,rtol=4e-6,
                                           first_restart=8 if self.method == "jacobi_fast" else None)
                states[first:last] = self.right(z)
        if initial is not None:
            states += initial
            b = b_initial
        stream.synchronize()
        self.ledger["gpu_state_seconds"] += perf_counter() - started

        start_audit = perf_counter()
        x64 = cp.asarray(x,dtype=cp.complex128)
        audit_resid = np.empty(len(f),dtype=float)
        self._audit(x64,f,states,total,audit_resid,np.arange(len(f)))
        stream.synchronize()
        self.ledger["fp64_audit_seconds"] += perf_counter()-start_audit

        if fallback and np.any((audit_resid > 1e-5) | ~np.isfinite(audit_resid)):
            bad = np.flatnonzero((audit_resid > 1e-5) | ~np.isfinite(audit_resid))
            retry_start = perf_counter()
            ids = cp.asarray(bad)
            right = FourierLocal(self.worker,self.physical,x,0j).apply
            for first in range(0,len(bad),self.width):
                part = ids[first:first+self.width]
                z,_=restarted_gmres(cp,lambda v:self.apply_state(right(v)),b[part],restart=64,
                                   max_steps=512,rtol=3e-6)
                states[part] = right(z)
            self.ledger["fallback_rhs"] += len(bad)
            self.ledger["gpu_state_seconds"] += perf_counter()-retry_start
            audit_start = perf_counter()
            self._audit(x64,f,states,total,audit_resid,bad)
            stream.synchronize()
            self.ledger["fp64_audit_seconds"] += perf_counter()-audit_start
            if self.residual_refinement:
                self._correct_near_residual(x64, f, states, total, audit_resid, right)

        return states,total,audit_resid

    def _correct_near_residual(self, contrast, incident, state, total, residual, right):
        """Correct borderline FP32 states using a right-hand side formed by the FP64 original VIE."""
        cp = self.xp
        stream = cp.cuda.get_current_stream()
        near = np.flatnonzero((residual > 1e-5) & (residual <= 1e-3))
        width = min(8, self.width)
        for first in range(0, len(near), width):
            indices = near[first:first + width]
            saved_state, saved_total = state[indices], total[indices]
            saved_residual = residual[indices].copy()
            audit_start = perf_counter()
            j = cp.asarray(saved_state, dtype=cp.complex128)
            f = cp.asarray(incident[indices], dtype=cp.complex128)
            g = self.worker.apply(j, audit=True)
            defect = cp.asarray(f * contrast - (j - contrast * g), dtype=cp.complex64)
            stream.synchronize()
            self.ledger["fp64_audit_rhs"] += len(indices)
            self.ledger["fp64_audit_seconds"] += perf_counter() - audit_start

            solve_start = perf_counter()
            z, _ = restarted_gmres(cp, lambda v: self.apply_state(right(v)), defect,
                                   restart=24, max_steps=128, rtol=5e-3)
            state[indices] = saved_state + right(z)
            stream.synchronize()
            self.ledger["gpu_state_seconds"] += perf_counter() - solve_start

            audit_start = perf_counter()
            self._audit(contrast, incident, state, total, residual, indices)
            accepted = np.isfinite(residual[indices]) & (residual[indices] < saved_residual)
            rejected = indices[~accepted]
            if len(rejected):
                state[rejected] = saved_state[~accepted]
                total[rejected] = saved_total[~accepted]
                residual[rejected] = saved_residual[~accepted]
            stream.synchronize()
            self.ledger["fp64_audit_seconds"] += perf_counter() - audit_start
            self.ledger["residual_correction_rhs"] += len(indices)
            self.ledger["residual_correction_qualified_rhs"] += int(np.sum(residual[indices] <= 1e-5))

    def _audit(self, contrast, incident, state, total, residual, indices):
        cp = self.xp
        # The original spectrum enters this pass as complex128, directly from quadrature.
        # FP32 Krylov and any preconditioner symbols play no role in this residual.
        width = min(8, self.width)
        for first in range(0,len(indices),width):
            part = indices[first:first+width]
            j = cp.asarray(state[part],dtype=cp.complex128)
            f = cp.asarray(incident[part],dtype=cp.complex128)
            g = self.worker.apply(j,audit=True)
            b = f*contrast
            denominator = cp.linalg.norm(b,axis=1)
            ratio = cp.linalg.norm(b-(j-contrast*g),axis=1)/cp.where(denominator>0,denominator,1.)
            residual[part] = to_host(cp,ratio)
            total[part] = cp.asarray(f+g,dtype=incident.dtype)
            self.ledger["fp64_audit_rhs"] += len(part)

    def solve(self, contrast, incident, *, mode_ids):
        from fresnel_dbim import StateSolution

        x = np.repeat(to_host(self.xp, contrast).reshape(-1), 3).astype(np.complex128)
        f = self.rows(incident)
        seed = None
        key = tuple(mode_ids)
        old = self.port_cache.get(key) if self.warm_ports and key[0][0] == "rx" else None
        if old is not None:
            previous, current, total, residual = old
            if np.array_equal(x,previous):
                self.ledger["exact_port_reuse_rhs"] += len(key)
                return StateSolution(self.fields(current),self.fields(total),residual)
            if np.linalg.norm(x-previous) <= .35*np.linalg.norm(previous):
                seed = total*self.xp.asarray(x,dtype=f.dtype)
        current, total, residual = self.solve_rows(x,f,fallback=True,initial=seed)
        if self.warm_ports and key[0][0] == "rx" and np.all(residual<=1e-5):
            self.port_cache.clear()
            self.port_cache[key] = x,current,total,residual
        return StateSolution(self.fields(current),self.fields(total),residual)

    def stats(self):
        return {**self.worker.calls, **self.ledger}


class FrequencyBackends:
    """One FFT workspace across all frequencies in an inference case."""
    def __init__(self, width, method, *, warm_ports=True, residual_refinement=False):
        self.width, self.method = width, method
        self.warm_ports = warm_ports
        self.residual_refinement = residual_refinement
        self.plans = {}
        self.all = {}

    def __call__(self, mhz, geometry):
        from fresnel_dbim import wave_number

        key = (int(mhz), geometry.n, geometry.width_m, geometry.center_z_m)
        if key not in self.all:
            k = wave_number(mhz)
            physical=Kernel3(geometry.n,side=geometry.width_m,k=k)
            self.all[key] = VectorBackend(physical,width=self.width,method=self.method,plans=self.plans,
                                          warm_ports=self.warm_ports,residual_refinement=self.residual_refinement)
        return self.all[key]

