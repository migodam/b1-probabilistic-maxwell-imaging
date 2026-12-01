"""Development-only public adaptive layer and fragmentation rules."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label
import torch

from carve_physics import host


# These thresholds are engineering choices for the exposed development intervention.
BAND_ENERGY_SHARE = .20
STALL_RELATIVE_GAIN = .02
REFRESH_RELATIVE_PORT_GAIN = .02
REFRESH_RELATIVE_CHANGE = .10
FRAGMENT_LOSS_GAIN = .02
FRAGMENT_PRIOR_GROWTH = 1.50


def material_statistics(material, grid, threshold):
    material = np.asarray(material).reshape(grid)
    binary = material > threshold
    _, components = label(binary)
    variation = np.abs(np.diff(material, axis=0)).sum()+np.abs(np.diff(material, axis=1)).sum()
    return dict(components=int(components), active_cells=int(binary.sum()), variation=float(variation))


def dark_next_band_share(space, chart, current, next_modes):
    """Energy in next shell of public masked residual adjoint, after removing visible modes."""
    if next_modes is None:
        return None
    residual = chart.ports.residual(current)
    gradient = chart.ports.adjoint(residual*chart.ports.wd)
    dark = gradient-space._visible(gradient)
    spectral = space._fft(dark).abs().square().sum(0)
    mask = space.mask
    ny, nx = space.shape
    iy = torch.arange(ny, device=mask.device)
    ix = torch.arange(nx, device=mask.device)
    next_band_y = (iy < next_modes) | (iy >= ny-next_modes)
    next_band_x = (ix < next_modes) | (ix >= nx-next_modes)
    shell = next_band_y[:,None] & next_band_x[None,:] & ~mask
    total = float(spectral.sum())
    return None if total <= 0 else float(spectral[shell].sum())/total


def assess_update(context, background, proposal, origin_row, candidate_row):
    stretch = context.case.upper-context.case.lower
    threshold = context.case.lower+.10*stretch
    b, p = host(background), host(proposal)
    initial = material_statistics(b, context.case.shape, threshold)
    candidate = material_statistics(p, context.case.shape, threshold)
    difference = p-b
    origin_norm = np.linalg.norm(b)
    normalized_change = float(np.linalg.norm(difference)/max(origin_norm,.05*stretch*b.size**.5,1e-30))
    old_prior = float(context.reg.value(background))
    new_prior = float(context.reg.value(proposal))
    gain = (origin_row["phi"]-candidate_row["phi"])/max(origin_row["phi"],1e-30)
    fragmentation = candidate["components"] > max(initial["components"]+2,2*initial["components"])
    excessive = (fragmentation and new_prior > FRAGMENT_PRIOR_GROWTH*old_prior and
                 gain < FRAGMENT_LOSS_GAIN)
    relative_port_gain = (
        (origin_row["train_res"]-candidate_row["train_res"])/max(origin_row["train_res"],1e-30))
    info = dict(components_at_threshold=candidate["components"],
                background_components_at_threshold=initial["components"],
                component_contrast_threshold=threshold, variation=candidate["variation"],
                background_variation=initial["variation"], active_cells=candidate["active_cells"],
                background_active_cells=initial["active_cells"], weak_prior=new_prior,
                background_weak_prior=old_prior, delta_material_relative_norm=normalized_change,
                delta_material_positive_mass=float(np.maximum(difference,0).sum()),
                delta_material_negative_mass=float(np.maximum(-difference,0).sum()),
                relative_original_objective_gain=gain, relative_original_port_gain=relative_port_gain,
                fragmentation_pruned=excessive)
    refresh = (not excessive and gain > 0 and relative_port_gain >= REFRESH_RELATIVE_PORT_GAIN
               and normalized_change >= REFRESH_RELATIVE_CHANGE)
    return info, not excessive, refresh
