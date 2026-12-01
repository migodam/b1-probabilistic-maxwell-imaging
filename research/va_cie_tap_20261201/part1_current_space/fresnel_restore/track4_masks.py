"""Frozen Track 4 Fresnel masking functions, with their NumPy dependency only.

Source: .artifacts/hc_cie_parallel_20261129/track4_array_wavefront/
fresnel/prepare.py. Source and receiver masks must remain the archived ones.
"""

import numpy as np


def directions(degrees):
    return np.stack((np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))), axis=1)


def edge_keys(degrees_tx, degrees_rx, colocated):
    if not colocated:
        return np.arange(len(degrees_rx) * len(degrees_tx)).reshape(
            len(degrees_rx), len(degrees_tx)
        )
    a, b = degrees_tx[None, :].astype(int), degrees_rx[:, None].astype(int)
    return np.minimum(a, b) * 360 + np.maximum(a, b)


def deduplicate(mask, keys, forbidden=()):
    eligible = np.flatnonzero(mask)
    candidates = eligible[~np.isin(keys.flat[eligible], tuple(forbidden))]
    _, first = np.unique(keys.flat[candidates], return_index=True)
    kept = np.zeros_like(mask)
    kept.flat[candidates[first]] = True
    return kept


def edge_set(keys, mask):
    return set(keys[mask].tolist())


def layout_masks(observed, keys, rx_degrees):
    ns = observed.shape[1]
    contiguous, interleaved = np.arange(ns // 2), np.arange(0, ns, 2)
    common_sources = np.intersect1d(contiguous, interleaved)
    unused_sources = np.setdiff1d(np.arange(ns), np.union1d(contiguous, interleaved))
    hold_rec_idx = np.flatnonzero((rx_degrees >= 245) & (rx_degrees < 305))
    tx_hold = observed.copy()
    tx_hold[:, np.union1d(contiguous, interleaved)] = False
    rx_hold = np.zeros_like(observed)
    rx_hold[np.ix_(hold_rec_idx, common_sources)] = observed[
        np.ix_(hold_rec_idx, common_sources)
    ]
    independent_tx = deduplicate(tx_hold, keys)
    independent_rx = deduplicate(rx_hold, keys, edge_set(keys, independent_tx))
    forbidden = edge_set(keys, tx_hold | rx_hold)
    holds = dict(
        source=independent_tx,
        receiver=independent_rx,
        source_all=tx_hold,
        receiver_all=rx_hold,
    )

    continuous_candidates = np.zeros_like(observed)
    continuous_candidates[:, contiguous] = observed[:, contiguous] & (
        rx_degrees[:, None] <= 180
    )
    interleaved_candidates = np.zeros_like(observed)
    rx_keep = (np.arange(len(rx_degrees)) % 2 == 0) & ~np.isin(
        np.arange(len(rx_degrees)), hold_rec_idx
    )
    interleaved_candidates[:, interleaved] = observed[:, interleaved] & rx_keep[:, None]
    c_unique = deduplicate(continuous_candidates, keys, forbidden)
    i_unique = deduplicate(interleaved_candidates, keys, forbidden)
    assert len(common_sources) and len(unused_sources)
    assert independent_tx.any() and independent_rx.any()

    c_final, i_final = np.zeros_like(observed), np.zeros_like(observed)
    for c, i in zip(contiguous, interleaved, strict=True):
        cr = np.flatnonzero(c_unique[:, c])
        ir = np.flatnonzero(i_unique[:, i])
        n = min(len(cr), len(ir))
        assert n >= 5
        c_final[cr[np.rint(np.linspace(0, len(cr) - 1, n)).astype(int)], c] = True
        i_final[ir[np.rint(np.linspace(0, len(ir) - 1, n)).astype(int)], i] = True

    for train in (c_final, i_final):
        assert np.all(~train | observed)
        assert len(edge_set(keys, train)) == train.sum()
        assert not (edge_set(keys, train) & forbidden)
        assert not np.any(train[:, unused_sources])
        assert not np.any(train[hold_rec_idx])
    assert c_final.sum() == i_final.sum()
    assert np.array_equal(
        c_final[:, contiguous].sum(axis=0), i_final[:, interleaved].sum(axis=0)
    )
    assert not (edge_set(keys, independent_tx) & edge_set(keys, independent_rx))
    return (
        dict(continuous=c_final, interleaved=i_final),
        holds,
        unused_sources,
        hold_rec_idx,
    )
