"""Train-visible Track C inputs drawn from the frozen TAP archives."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
TAP_ROOT = Path(os.environ.get('HC_CIE_TAP_ROOT', str(HERE.parents[1] / 'hc_cie_tap_campaign_20261130'))).resolve()
sys.path.insert(0, str(TAP_ROOT))
from campaign_inputs import (
    AUSTRIA_IDS, FRESNEL_2001_IDS, FRESNEL_2005_BALANCED_IDS, FRESNEL_2005_IDS,
    R13_IDS, R14_IDS, SRAP_EXTRA, SRAP_FULL, SRAP_HALF, SUPPLEMENT_BUNDLE, load_case,
)

COHORTS = {
    'r13': R13_IDS,
    'r14': R14_IDS,
    'srap': SRAP_FULL + SRAP_HALF + SRAP_EXTRA,
    'austria': AUSTRIA_IDS,
    'fresnel_2001': FRESNEL_2001_IDS,
    'fresnel_2005_archive': FRESNEL_2005_IDS,
    'fresnel_2005_balanced': FRESNEL_2005_BALANCED_IDS,
}
ARCHIVE_IDS = tuple(key for ids in COHORTS.values() for key in ids)
RANDOM_INDICES = (1, 2, 3, 4, 7, 10)
RANDOM_SEED = 20261130
RANDOM_IDS = tuple(f's2d_{i:03d}__pw360_random_missing_seed{RANDOM_SEED}' for i in RANDOM_INDICES)
RANDOM_PARENT = {key: f's2d_{i:03d}__pw360_10x20' for i, key in zip(RANDOM_INDICES, RANDOM_IDS, strict=True)}
ARRAY_NAMES = ('pw360_10x20', 'pw180_10x20', 'pw120_10x20', 'ls_arc_10x20',
               'ls_line_opposite_10x20', 'ls_line_same_10x20')
TENSOR_METADATA = frozenset({'sigma', 'noise_rms', 'noise_relative', 'noise_ball_relative',
                             'source_radius_m', 'receiver_radius_m'})


def dump_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                         encoding='utf-8')
    temporary.replace(path)


def observations(suite='archive'):
    if suite == 'archive':
        return ARCHIVE_IDS
    if suite == 'all':
        return ARCHIVE_IDS + RANDOM_IDS
    if suite == 'fresnel':
        return FRESNEL_2001_IDS + FRESNEL_2005_IDS + FRESNEL_2005_BALANCED_IDS
    if suite == 'arrays':
        return tuple(f's2d_{i:03d}__{array}' for i in RANDOM_INDICES for array in ARRAY_NAMES) + RANDOM_IDS
    if suite == 'random_missing':
        return RANDOM_IDS
    return COHORTS[suite]


def _mask_view(case, key):
    i = RANDOM_INDICES[RANDOM_IDS.index(key)]
    rng = np.random.default_rng(np.random.SeedSequence([RANDOM_SEED, i]))
    mask = case.mask.copy()
    for col in range(case.ns):
        rows = np.flatnonzero(mask[:, col])
        mask[rng.choice(rows, size=round(len(rows) * 0.2), replace=False), col] = False
    y = np.where(mask, case.Y, 0.)
    y.setflags(write=False)
    mask.setflags(write=False)
    coverage = float(mask.sum() / case.mask.sum())
    delta = case.delta * coverage**0.5 if case.delta is not None else None
    return replace(case, id=key, case_id=key, Y=y, mask=mask, delta=delta, suite='srap24_random_missing')


def load_public(obs_id, bundle=None):
    """Only read the online bundle. No fallback to archives outside it."""
    if obs_id not in ARCHIVE_IDS and obs_id not in RANDOM_IDS:
        raise KeyError(f'Unknown Track C observation: {obs_id}')
    path = Path(bundle) if bundle is not None else SUPPLEMENT_BUNDLE
    case = load_case(RANDOM_PARENT.get(obs_id, obs_id), bundle=path)
    # Exclude private asset paths and generator seeds. Preserve public noise-ball
    # metadata used by the frozen physics audit.
    case = replace(case, metadata={k: v for k, v in case.metadata.items() if k in TENSOR_METADATA})
    if obs_id in RANDOM_PARENT:
        case = _mask_view(case, obs_id)
    if case.mask.dtype != np.bool_ or case.Y.shape != case.mask.shape:
        raise ValueError(f'Invalid mask contract for {obs_id}')
    if not np.isfinite(case.Y).all() or np.any(case.Y[~case.mask] != 0):
        raise ValueError(f'Invalid observations for {obs_id}')
    return case


def describe_public(key, case):
    parent = RANDOM_PARENT.get(key, key)
    if key in FRESNEL_2001_IDS + FRESNEL_2005_BALANCED_IDS:
        evaluation = 'real_source_and_receiver'
    elif key in FRESNEL_2005_IDS:
        evaluation = 'real_source_directed_and_reciprocal_dedup_only'
    else:
        evaluation = 'synthetic_material'
    if parent in AUSTRIA_IDS:
        material_unit = 'austria_template'
    elif parent in FRESNEL_2001_IDS:
        material_unit = parent.split('_2GHz', 1)[0]
    elif parent in FRESNEL_2005_IDS + FRESNEL_2005_BALANCED_IDS:
        material_unit = parent.removeprefix('fresnel_2005_').partition('_')[0]
    else:
        material_unit = parent.split('__')[0]
    return dict(obs_key=key, parent_observation=parent, shape=list(case.shape), sources=case.ns,
                receivers=case.nr, valid_channels=int(case.mask.sum()), measured=case.measured,
                source_ids=case.source_ids.tolist(), receiver_ids=case.receiver_ids.tolist(),
                visible_counts_by_source=case.mask.sum(axis=0).tolist(),
                bounds=[case.lower, case.upper], wave_number=case.k0, disk_radius=case.radius,
                data_ball_radius=case.delta,
                cohort=case.cohort, suite=case.suite, evaluation=evaluation,
                material_unit=material_unit,
                derived_mask_seed=([RANDOM_SEED, RANDOM_INDICES[RANDOM_IDS.index(key)]]
                                   if key in RANDOM_IDS else None))


def freeze_manifest(path, bundle, suite):
    bundle = Path(bundle)
    ids = observations(suite)
    rows = [describe_public(key, load_public(key, bundle)) for key in ids]
    dump_json(path, dict(schema='hc_cie_track_c_public_v2', suite=suite, observations=rows,
                         source='TAP supplement_online with frozen Track C mask views'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=SUPPLEMENT_BUNDLE)
    parser.add_argument('--suite', choices=('archive', 'all', 'arrays', 'random_missing', 'fresnel', *COHORTS),
                        default='archive')
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    freeze_manifest(args.manifest, args.bundle, args.suite)


if __name__ == '__main__':
    main()
