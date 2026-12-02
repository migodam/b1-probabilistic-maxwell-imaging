"""Restricted nine-point and FFT Galerkin metrics in native coefficients."""
from collections import Counter
from dataclasses import replace
from math import isqrt, pi
from time import perf_counter

import numpy as np
import torch

from pcie_core import PDEMetric, synchronise
from volume_engine import VolumeEngine


class RestrictedMetric:
    """Cache the two operators on exactly the same synthesis columns."""

    def __init__(self, geometry, green, ports, weights, counts, config):
        self.geometry, self.green, self.ports = geometry, green, ports
        self.weights, self.counts, self.config = weights, counts, config
        self.refresh = []
        self.stage = self.factor = self.ref = self.blocks = None
        self.last = 0
        self.fallback = PDEMetric(geometry, ports, weights, counts,
                                  replace(config, mode=config.restricted_fallback))
        self.wd = self.fallback.wd
        self.mask = self.fallback.mask.detach().cpu().numpy()
        self.groups = {}
        for i, column in enumerate(self.mask.T):
            self.groups.setdefault(column.tobytes(), []).append(i)

    def _state_columns(self, synthesis, material):
        chunks = synthesis.split(self.config.pack_rhs, 1)
        if self.config.mode == "restricted_exact":
            return -torch.cat([self.green.apply(value) for value in chunks], dim=1)
        if self.factor is None:
            geometry = self.geometry
            self.factor = VolumeEngine(
                geometry["kernel"], geometry["shape"], torch.zeros_like(material),
                k=geometry["k"], side_length=geometry["length"], radius=geometry["radius"],
                device=material.device, dtype=self.ports.matrix.dtype,
                backend=geometry.get("backend", "auto"), reduce_to_support=False)
            self.counts.update(self.factor.counts)
            self.last_counts = Counter(self.factor.counts)
        solved = torch.cat([self.factor._auxiliary(value, adjoint=False).clone() for value in chunks], 1)
        self.counts.update(self.factor.counts-self.last_counts)
        self.last_counts = Counter(self.factor.counts)
        self.counts["pcie_restricted_background_RHS"] += synthesis.shape[1]
        return self.factor.shift*solved

    def _space(self, space, m, grad, step):
        self.stage = space
        self.blocks = self.ref = None
        frequencies = space.frequencies
        rows = len(frequencies)
        eta = getattr(space, "n_eta", 0)
        n = m.numel()
        ny, nx = self.geometry["shape"]
        cap = min(self.config.restricted_columns, isqrt(self.config.restricted_work//(n*len(self.groups))))
        selected = torch.arange(rows, device=m.device)
        halfwidth = None
        if rows+eta > cap and self.config.restricted_coarse and self.config.augmented_every and cap-eta >= 4:
            halfwidth = isqrt(cap-eta)//2
            iy, ix = torch.div(frequencies, nx, rounding_mode="floor"), frequencies%nx
            keep_y = (iy < halfwidth) | (iy >= ny-halfwidth)
            keep_x = (ix < halfwidth) | (ix >= nx-halfwidth)
            selected = (keep_y & keep_x).nonzero().reshape(-1)
        work = n*(len(selected)+eta)**2*len(self.groups)
        if len(selected)+eta > cap or grad.shape[0] != rows+eta:
            self.refresh.append(dict(step=step, reason="restricted_limit", native_rows=grad.shape[0],
                                     cost_proxy=work))
            return
        start = perf_counter()
        modes = frequencies.index_select(0, selected)
        fy, fx = torch.div(modes, nx, rounding_mode="floor").to(m.dtype), (modes%nx).to(m.dtype)
        cells = torch.arange(n, device=m.device)
        cy, cx = torch.div(cells, nx, rounding_mode="floor").to(m.dtype), (cells%nx).to(m.dtype)
        phase = (2*pi/ny)*cy[:, None]*fy + (2*pi/nx)*cx[:, None]*fx
        basis = torch.polar(torch.full_like(phase, n**-.5), phase).to(grad.dtype)
        visible = {int(source): b for selected, b, _ in space.groups
                   for source in selected.detach().cpu().numpy()}
        self.blocks = []
        for cols in self.groups.values():
            v = visible.get(cols[0])
            coefficient_rows = selected
            synthesis = basis if v is None else (basis-v@(v.mH@basis))
            if v is not None and eta:
                synthesis = torch.cat((synthesis, v), dim=1)
                coefficient_rows = torch.cat((selected, rows+torch.arange(v.shape[1], device=m.device)))
            if getattr(space, "roi", None) is not None:
                synthesis = synthesis*space.roi
            state_columns = self._state_columns(synthesis, m)
            src = torch.as_tensor(cols, device=m.device)
            picked = torch.as_tensor(np.flatnonzero(self.mask[:, cols[0]]), device=m.device)
            data = self.ports.matrix.index_select(0, picked) @ synthesis
            self.counts["pcie_restricted_setup_port_RHS"] += synthesis.shape[1]
            self.blocks.append(dict(synthesis=synthesis, state_columns=state_columns, data=data, sources=src,
                                    coefficient_rows=coefficient_rows,
                                    eye=torch.eye(synthesis.shape[1], device=m.device, dtype=grad.dtype)))
        synchronise(m.device)
        self.refresh.append(dict(step=step, reason="restricted_space", native_rows=grad.shape[0],
                                 reduced_rows=len(selected)+eta, coarse_halfwidth=halfwidth,
                                 cost_proxy=work, groups=len(self.blocks), wall_s=perf_counter()-start))

    def _snapshot(self, m, beta, step, reason, change):
        start = perf_counter()
        self.ref, self.beta, self.last = m.clone(), beta, step
        w = (m+1./beta).reciprocal()
        for block in self.blocks:
            action = w[:, None]*(block["synthesis"]+m[:, None]*block["state_columns"])
            state = action.mH @ action
            ridge = 128*torch.finfo(m.dtype).eps*state.diagonal().real.amax()
            factor, status = torch.linalg.cholesky_ex(state+ridge*block["eye"])
            if bool(status):
                factor = block["eye"]
                self.counts["pcie_restricted_invalid_state_factor"] += 1
            data, src = block["data"], block["sources"]
            dual = torch.cholesky_solve(data.mH, factor)
            gram = data @ dual
            gram = (gram+gram.mH)*.5
            diag = self.weights[src]/self.fallback.safe_wd[src]
            eye = torch.eye(data.shape[0], device=m.device, dtype=data.dtype)
            port_factor, status = torch.linalg.cholesky_ex(gram[None]+diag[:, None, None]*eye)
            valid = (status == 0) & self.fallback.active[src]
            if not bool(valid.all()):
                port_factor = torch.where(valid[:, None, None], port_factor, eye)
            block.update(factor=factor, dual=dual, port_factor=port_factor, valid=valid)
            self.counts["pcie_restricted_state_Grams"] += 1
            self.counts["pcie_restricted_state_cholesky"] += 1
            self.counts["pcie_restricted_setup_RHS"] += data.shape[0]
            self.counts["pcie_restricted_port_cholesky"] += src.numel()
        synchronise(m.device)
        self.refresh.append(dict(step=step, reason=reason, relative_change=change,
                                 wall_s=perf_counter()-start))

    def apply_coeff(self, space, gradient, material, beta, step):
        if space is not self.stage:
            self._space(space, material, gradient, step)
        if self.blocks is None:
            if self.config.restricted_fallback == "identity":
                return gradient
            self.fallback.update(material, beta, step)
            return space.adjoint(self.fallback.apply(space.apply(gradient)))
        age = step-self.last
        change = None
        if self.ref is None or beta != self.beta:
            amend = "restricted_initial"
        elif age >= self.config.max_age:
            amend = "restricted_max_age"
        else:
            amend = None
            if age >= self.config.check_every and age % self.config.check_every == 0:
                change = float(((material-self.ref).abs()/(.5*(material+self.ref)+1./beta)).amax())
                if change > self.config.change:
                    amend = "restricted_material_change"
        if amend:
            self._snapshot(material, beta, step, amend, change)
        result = torch.zeros_like(gradient)
        for block in self.blocks:
            cols, coeffs = block["sources"], block["coefficient_rows"]
            rhs = gradient[coeffs[:, None], cols]
            answer = torch.cholesky_solve(rhs, block["factor"])
            port_rhs = (block["dual"].mH@rhs).T.unsqueeze(-1)
            correction = torch.cholesky_solve(port_rhs, block["port_factor"]).squeeze(-1).T
            correction = torch.where(block["valid"], correction, 0.)
            answer = (answer-block["dual"]@correction)/self.weights[cols]
            result[coeffs[:, None], cols] = answer
            self.counts["pcie_restricted_state_cholesky_RHS"] += cols.numel()
            self.counts["pcie_restricted_port_cholesky_RHS"] += cols.numel()
        return result

    def close(self):
        self.fallback.close()
        self.refresh.extend(self.fallback.refresh)
        if self.factor is not None:
            self.factor.close()
