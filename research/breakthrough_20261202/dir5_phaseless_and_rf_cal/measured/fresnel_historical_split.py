"""Port-orbit split copied from HC-CIE Track 3 prepare_measured.py.

See the original report for the frozen geometry and ordering contract.
"""
import numpy as np

COLOCATION_TOL_METERS = 1e-8


def port_identities(sources, receivers):
    """Equal coordinate keys, independent of nominal Tx/Rx index and role."""
    points, ids = [], []
    for coordinate in np.vstack((receivers, sources)):
        if len(points):
            matches = np.flatnonzero(np.linalg.norm(np.array(points) - coordinate, axis=1) <= COLOCATION_TOL_METERS)
        else:
            matches = np.array([], dtype=int)
        if len(matches) > 1:
            raise ValueError("An antenna coordinate has ambiguous aliases.")
        if not len(matches):
            points.append(coordinate)
            ids.append(len(points) - 1)
        else:
            ids.append(int(matches[0]))
    identities = np.array(ids, dtype=np.int32)
    rx_ids, tx_ids = identities[:len(receivers)], identities[len(receivers):]
    if len(np.unique(rx_ids)) != len(receivers) or len(np.unique(tx_ids)) != len(sources):
        raise ValueError("Duplicated same-role coordinate in source or receiver geometry.")
    low = np.minimum(rx_ids[:, None], tx_ids[None, :])
    high = np.maximum(rx_ids[:, None], tx_ids[None, :])
    orbit = low * len(points) + high
    return rx_ids, tx_ids, orbit, len(points)


def take_unseen_orbits(candidates, orbit, used_orbits):
    selected = np.zeros_like(candidates)
    for rx, tx in zip(*np.nonzero(candidates), strict=True):
        orbit_id = int(orbit[rx, tx])
        if orbit_id not in used_orbits:
            selected[rx, tx] = True
            used_orbits.add(orbit_id)
    return selected


def split(layout, acquired, rx_identity, tx_identity, orbit, receiver_degrees):
    tx_held = np.zeros(len(tx_identity), dtype=bool)
    if layout == "txrx180":
        tx_held[::4] = True
    train_receivers = (receiver_degrees < 180) & ~np.isin(rx_identity, tx_identity[tx_held])
    train = acquired & train_receivers[:, None] & ~tx_held[None, :]
    rx_candidates = acquired & (receiver_degrees >= 180)[:, None] & ~tx_held[None, :]
    tx_candidates = acquired & tx_held[None, :]
    train_orbits = set(orbit[train])
    reserved_orbits = train_orbits.copy()
    # Keep both train orientations when genuinely acquired. Score one deterministic
    # orientation per orbit, prioritizing unobserved Tx then unobserved Rx.
    mask_tx = take_unseen_orbits(tx_candidates, orbit, reserved_orbits)
    mask_rx = take_unseen_orbits(rx_candidates, orbit, reserved_orbits)
    rx_orbits, tx_orbits = set(orbit[mask_rx]), set(orbit[mask_tx])
    if (len(rx_orbits) != mask_rx.sum() or len(tx_orbits) != mask_tx.sum()
            or rx_orbits & tx_orbits or train_orbits & (rx_orbits | tx_orbits)
            or np.any((train | mask_rx | mask_tx) & ~acquired)
            or not np.array_equal(train.any(axis=0), ~tx_held)
            or np.any(train.any(axis=1) & mask_rx.any(axis=1))
            or not mask_rx.any() or (np.any(tx_held) and not np.array_equal(mask_tx.any(axis=0), tx_held))):
        raise ValueError(f"Non-disjoint or empty training and evaluation groups: {layout}")
    return train, mask_tx, mask_rx, tx_held, dict(
        train_orbits=len(train_orbits), hold_rx_orbits=len(rx_orbits), hold_tx_orbits=len(tx_orbits),
        train_directed=int(train.sum()), hold_rx_directed=int(mask_rx.sum()), hold_tx_directed=int(mask_tx.sum()),
        hold_rx_candidates=int(rx_candidates.sum()), hold_tx_candidates=int(tx_candidates.sum()),
        raw_unused_directed=int((acquired & ~(train | mask_tx | mask_rx)).sum()),
        train_rx_count=int(train.any(axis=1).sum()), hold_rx_receiver_count=int(mask_rx.any(axis=1).sum()),
        rx_receiving_at_held_tx_excluded=int((np.isin(rx_identity, tx_identity[tx_held]) & (receiver_degrees < 180)).sum()),
        rx_masks_per_source_unique=int(len(np.unique(train[:, ~tx_held], axis=1).T)),
    )
