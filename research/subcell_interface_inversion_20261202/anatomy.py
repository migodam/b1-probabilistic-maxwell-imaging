"""Independent image metrics on a common physical grid."""

import numpy as np
from scipy.ndimage import label

from study_data import OLD_CODE

from materials import CAVITY, DISKS, SIDE, STRIPS, contrast, polygon_mask


def raster(n):
    return ((np.arange(n) + .5) / n - .5) * SIDE


def grid_point_indices(points, n):
    return np.floor((np.asarray(points) / SIDE + .5) * n).astype(int).clip(0, n - 1)


def fraction_at_gap(decode):
    t = np.linspace(.12, .88, 171)[:, None]
    lines = []
    for v in STRIPS:
        start, end = .5 * (v[0] + v[3]), .5 * (v[1] + v[2])
        lines.append(start + t * (end - start))
    left, right = lines
    middle = .5 * (left + right)
    inner = decode(*middle.T)[0] - 1
    a, b = (decode(*side.T)[0] - 1 for side in lines)
    air, left_high, right_high = inner <= .6, a >= 2.9, b >= 2.9
    return dict(gap_air_fraction=float(np.mean(air)),
                strip_core_fraction=float((np.mean(left_high) + np.mean(right_high)) / 2),
                gap_and_strips_fraction=float(np.mean(air & left_high & right_high)))


def shell_geometry(x, y, estimate):
    n = estimate.shape[0]
    cavity = polygon_mask(x, y, CAVITY)
    cavity_values = estimate[cavity]
    result = dict(cavity_rms=float(np.sqrt(np.mean(cavity_values**2))),
                  cavity_mean_eps=1 + float(np.mean(cavity_values)),
                  cavity_air_fraction=float(np.mean(cavity_values <= .6)))
    ix, iy = grid_point_indices(np.mean(CAVITY, axis=0), n)
    for threshold, tag in ((.6, 'air'), (2.7, 'low')):
        tags, _ = label(estimate <= threshold)
        exterior = np.unique(np.r_[tags[0], tags[-1], tags[:, 0], tags[:, -1]])
        component = tags[iy, ix]
        enclosed = bool(component and component not in exterior)
        area = tags == component if enclosed else np.zeros_like(cavity)
        result[f'cavity_centroid_{tag}_enclosed'] = enclosed
        result[f'cavity_iou_{tag}'] = float(np.sum(area & cavity) / np.sum(area | cavity))
    return result


def sparse_geometry(estimate):
    n = estimate.shape[0]
    tags, _ = label(estimate >= 1.75)
    sizes = np.bincount(tags.ravel())
    xy = np.array([(x, y) for x, y, *_ in DISKS])
    ix, iy = grid_point_indices(xy, n).T
    centers = tags[iy, ix]
    occupied = np.unique(centers[centers > 0])
    counted = np.flatnonzero(sizes[1:] >= 4) + 1
    return dict(sparse_centers_high=int(np.count_nonzero(centers)), sparse_centers_distinct=int(len(occupied)),
                sparse_components_at_least_four=int(len(counted)),
                sparse_false_bodies=int(len(np.setdiff1d(counted, occupied))))


def relative_material(estimate, truth, inside):
    delta = estimate - truth
    scale = np.linalg.norm(truth)
    return dict(material_L2=float(np.linalg.norm(delta) / scale),
                target_relative_L2=float(np.linalg.norm(delta[inside]) / np.linalg.norm(truth[inside])),
                background_relative_to_truth=float(np.linalg.norm(delta[~inside]) / scale),
                background_rms=float(np.sqrt(np.mean(delta[~inside]**2))),
                eps_min=1 + float(estimate.min()), eps_max=1 + float(estimate.max()))


def evaluate(shape, decode, anatomy_n=512, l2_n=1024):
    axis = raster(anatomy_n)
    x, y = axis[None, :], axis[:, None]
    estimate = decode(x, y)[0] - 1
    truth = contrast(shape, x, y)
    support_cut = .225 if shape == 'gaussian' else .01
    scores = relative_material(estimate, truth, truth >= support_cut)
    if shape == 'shell':
        scores.update(shell_geometry(x, y, estimate))
    elif shape == 'corner_gap':
        scores.update(fraction_at_gap(decode))
    elif shape == 'sparse':
        scores.update(sparse_geometry(estimate))
    l2_axis = raster(l2_n)
    physical = contrast(shape, l2_axis[None, :], l2_axis[:, None])
    photo = decode(l2_axis[None, :], l2_axis[:, None])[0] - 1
    dense = relative_material(photo, physical, physical >= support_cut)
    dense.update({key: value for key, value in scores.items() if key not in dense})
    dense['material_L2_grid_change'] = abs(dense['material_L2'] - scores['material_L2'])
    return dense, dict(axis=axis, eps=estimate + 1, true_eps=truth + 1)
