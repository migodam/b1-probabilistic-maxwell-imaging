"""Training-only indicators and fixed grids for amplitude calibration."""

from time import perf_counter, process_time

import numpy as np
from scipy import ndimage

SAMPLERS = ("osm", "dsm", "lsm", "focus")
FLOOR = np.finfo(float).tiny


def source_groups(mask):
    """Group sources with identical observed receiver indices."""
    groups = {}
    for source, keep in enumerate(mask.T):
        groups.setdefault(tuple(np.flatnonzero(keep)), []).append(source)
    return tuple((np.asarray(rows, dtype=int), np.asarray(cols, dtype=int))
                 for rows, cols in groups.items())


def sampling_maps(S, E, Y, mask, *, lsm_regularization=0.10):
    """Compute indicators with known receive Green responses and incident fields.

    The operators use the experiment's native field signs and scales. For LSM,
    each block is an actually measured rectangular subset of the multistatic
    matrix. The regularized point-source test also checks its reachable content.
    """
    start, cpu = perf_counter(), process_time()
    Y = np.where(mask, Y, 0)
    power_s = (abs(S) ** 2).T @ mask.astype(float)
    power_y = np.sum(abs(Y) ** 2, axis=0)
    back = S.conj().T @ Y
    denominator = np.sqrt(power_s * power_y[None, :])
    correlation = np.divide(back, denominator, out=np.zeros_like(back), where=denominator > 0)
    illuminated = abs(E)
    illumination_sum = np.maximum(np.sum(illuminated, axis=1), FLOOR)
    osm = np.sum(illuminated * abs(correlation) ** 2, axis=1) / illumination_sum
    dsm = np.sum(illuminated * abs(correlation), axis=1) / illumination_sum
    # A normalized matched filter against the actual same-pixel Born template.
    template_power = np.sum(power_s * illuminated ** 2, axis=1)
    focus = abs(np.sum(E.conj() * back, axis=1)) / np.sqrt(
        np.maximum(template_power * np.sum(power_y), FLOOR)
    )

    common_rows = np.flatnonzero(np.all(mask, axis=1))
    candidate_blocks = list(source_groups(mask))
    if 1 < len(common_rows) and len(candidate_blocks) > 1:
        candidate_blocks.append((common_rows, np.arange(mask.shape[1])))
    lsm_sum = np.zeros(S.shape[1])
    lsm_weight = 0
    lsm_blocks = []
    for rows, cols in candidate_blocks:
        if min(len(rows), len(cols)) < 2:
            continue
        y = Y[np.ix_(rows, cols)]
        u, sv, _ = np.linalg.svd(y, full_matrices=False)
        if not sv[0] > 0:
            continue
        template = S[rows]
        relative = sv / sv[0]
        test = u.conj().T @ template
        concentration = abs(test) ** 2 / np.maximum(np.sum(abs(template) ** 2, axis=0), FLOOR)
        filter_weight = relative / (relative ** 2 + lsm_regularization ** 2)
        retained = relative * filter_weight
        reachable = (2 * retained - retained ** 2) @ concentration
        density = filter_weight ** 2 @ concentration
        lsm_sum += len(cols) * (reachable / np.sqrt(np.maximum(density, FLOOR)))
        lsm_weight += len(cols)
        lsm_blocks.append(dict(receivers=len(rows), sources=len(cols),
                               above_regularizer=int(np.count_nonzero(relative >= lsm_regularization))))
    maps = dict(osm=osm, dsm=dsm, lsm=lsm_sum / max(lsm_weight, 1), focus=focus)
    return maps, dict(map_wall_s=perf_counter() - start, map_cpu_s=process_time() - cpu,
                      lsm_blocks=lsm_blocks, measured_entries=int(np.count_nonzero(mask)))


def compress_indicator(values, shape, *, support_fraction=0.25, floor_relative=0.20):
    """Retain a frozen area fraction; preserve low-score holes and graded weights."""
    image = np.asarray(values, dtype=float).reshape(shape)
    image = ndimage.gaussian_filter(image, sigma=0.65, mode="nearest")
    values = np.maximum(image.ravel(), 0)
    peak = float(np.max(values))
    if peak <= 0 or not np.isfinite(peak):
        return np.zeros(shape).ravel()
    low, high = np.percentile(values, (10, 99))
    if high - low <= 32 * np.finfo(float).eps * peak:
        return np.zeros(shape).ravel()
    values = np.clip((values - low) / (high - low), 0, 1)
    area = max(1, int(np.ceil(support_fraction * values.size)))
    cutoff = max(floor_relative, np.partition(values, values.size - area)[values.size - area])
    support = values >= cutoff
    if np.count_nonzero(support) > area:
        # Stable base order resolves tied raster scores deterministically.
        order = np.argsort(-values, kind="stable")
        support[order[area:]] = False
    return np.where(support, values, 0.0)
