"""Native FFT-TSOM current spaces and NIE/CIE band material proposals."""
from functools import partial
from math import ceil, sqrt
from types import SimpleNamespace

import torch

import assets
from fh_cie import DiskCurrentSpace
from gpu_solver import TorchGreen, material_update
from large_data import DOMAIN_SIZE, make_kernel
from physics_avl_cie import CurrentSpace, current_step, receiver_modes


CIE_METHODS = ("hard_cie", "vl_hard_cie", "soft_cie", "vl_soft_cie", "nie")
METHODS = (*CIE_METHODS, "dbim")


class HardDiskSpace(CurrentSpace):
    """Fourier coefficients transmitted through the complement of the receiver modes."""

    def __init__(self, shape, modes, groups, roi, **options):
        super().__init__(shape, modes, groups, coefficient=True, **options)
        self.roi = roi[:, None]

    def apply(self, coefficients):
        return self.roi * super().apply(coefficients)

    def adjoint(self, current):
        return super().adjoint(self.roi * current)


def estimate_cie_state(band, roi, count):
    mask = roi.detach().cpu().numpy()
    public = SimpleNamespace(B=band.B, S=band.S*mask[None, :], Y=band.Y,
                             mask=band.mask, measured=False, delta=None, metadata={})
    return receiver_modes(public, min(band.nr, max(15, ceil(band.k))), count)


class CIEBand:
    def __init__(self, model, method, entry):
        if method not in CIE_METHODS:
            raise ValueError(method)
        self.model, self.method = model, method
        self.counts = model.counts
        self.material = entry.material.to(torch.float32)
        self.upper = model.upper.to(torch.float32)
        self.lower = torch.zeros_like(self.upper)
        self.roi = model.roi
        self.b = model.b.to(torch.complex64)
        self.ports = model.make_ports(torch.complex64)
        self.weights = (self.b.abs().square().sum(0)).clamp_min(1e-30).reciprocal()
        self.green = TorchGreen(model.kernel, model.shape, self.counts, device=model.device,
                                dtype=torch.complex64)
        determined, self.groups = estimate_cie_state(model.band, model.roi, self.counts)
        self.determined = torch.as_tensor(determined, device=model.device, dtype=torch.complex64)
        self.anchor = entry.current.to(torch.complex64)
        self.bg_at_anchor = self.b + self.green.apply(self.anchor)
        self.hard = method in ("hard_cie", "vl_hard_cie", "nie")
        self.affine_soft = not self.hard and model.settings.get("soft_affine_anchor", False)
        self.lossy = method.startswith("vl_")
        self.current = self.anchor
        self.space, self.stage, self.gradient, self.direction = None, None, None, None
        self.init_record = {}

    def configure(self, stage, beta, depth):
        model = self.model
        electrical = model.band.electrical
        mode_scale = (1., 2., sqrt(1 + model.upper_scalar))[stage]
        modes = min(model.shape[0]//2, max(5, ceil(mode_scale*electrical) + 1))
        space_cls = HardDiskSpace if self.hard else DiskCurrentSpace
        self.space = space_cls(model.shape, modes, self.groups, self.roi, device=model.device,
                               dtype=torch.complex64, counts=self.counts)
        if self.stage != stage:
            if self.hard:
                reference = self.current - self.determined
                previous_space = getattr(self, "previous_space", None)
                if previous_space is None:
                    self.coefficients = self.space.adjoint(reference)
                else:
                    self.coefficients = self.space.transport(self.coefficients, previous_space)
                self.current = self.determined + self.space.apply(self.coefficients)
                self.previous_space = self.space
            elif not self.affine_soft:
                self.current = self.space.apply(self.space.adjoint(self.current))
            # With an affine origin, directions alone occupy the nested soft space.
            # A previously accepted increment remains legal when Fourier modes increase.
            row = dict(stage=stage, Fourier_halfwidth=modes, hard_visible_locked=self.hard,
                       affine_soft_warm=self.affine_soft,
                       visible_rank=sum(group[1].shape[1] for group in self.groups))
            if self.stage is None:
                norm = torch.linalg.vector_norm(self.anchor).clamp_min(1e-30)
                defect = self.current-self.material[:, None]*(self.b+self.green.apply(self.current))
                rhs_norm = torch.linalg.vector_norm(self.material[:, None]*self.b).clamp_min(1e-30)
                row.update(legal_warm_current_relative_error=float(torch.linalg.vector_norm(self.current-self.anchor)/norm),
                           warm_original_state_defect=float(torch.linalg.vector_norm(defect)/rhs_norm))
            self.init_record = row
        self.stage = stage
        self.gradient, self.direction = None, None
        depth = depth if self.lossy else 0.
        if depth:
            lossy_kernel = make_kernel(model.shape[0], electrical, alpha=depth/DOMAIN_SIZE)
            self.active_green = TorchGreen(lossy_kernel, model.shape, self.counts,
                                           device=model.device, dtype=torch.complex64)
            self.field = self.bg_at_anchor+self.active_green.apply(self.current-self.anchor)
        else:
            self.active_green = self.green
            self.field = self.b+self.green.apply(self.current)
        self.current_beta = beta if self.method == "nie" else 6.
        self.current_step = partial(current_step, beta=self.current_beta, greens=self.active_green, ports=self.ports,
                                    weights=self.weights, space=self.space, wd=self.ports.wd,
                                    sourcewise=self.hard)
        self.beta, self.depth = beta, depth

    def step(self):
        self.current, self.field, self.gradient, self.direction, length = self.current_step(
            self.current, self.field, self.material, self.gradient, self.direction)
        if self.hard:
            self.coefficients = self.coefficients + self.direction * length
        steps = 0 if self.method == "nie" else 3
        self.material = material_update(self.current, self.field, self.material, self.beta, self.weights,
                                        self.lower, self.upper, self.model.reg, self.counts, steps=steps)
        self.counts["auxiliary_material_current_steps"] += 1
        return self.material
