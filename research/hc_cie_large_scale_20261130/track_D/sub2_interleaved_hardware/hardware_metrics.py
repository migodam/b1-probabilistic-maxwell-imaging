"""Target-free reciprocal channel and Fourier coverage metrics."""
from __future__ import annotations

import numpy as np


def unordered_channels(tx_keys, rx_keys, mask):
    """Return physical port pair IDs in source-major order, retaining orientation separately."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (len(rx_keys), len(tx_keys)):
        raise ValueError("Receiver-by-source mask has mismatched channels")
    it, ir = np.nonzero(mask.T)
    directed = [(tx_keys[t], rx_keys[r]) for t, r in zip(it, ir, strict=True)]
    unordered = [tuple(sorted(edge)) for edge in directed]
    return it, ir, directed, unordered


def ewald_metrics(tx, rx, k, roi_lengths, mask=None):
    """Point-origin far-field loci for point transmitters and receivers; no target is read."""
    tx, rx = np.asarray(tx), np.asarray(rx)
    dim = tx.shape[1]
    valid = np.ones((len(rx), len(tx)), bool) if mask is None else np.asarray(mask, dtype=bool)
    if valid.shape != (len(rx), len(tx)):
        raise ValueError("Ewald mask has mismatched positions")
    tx_dir = tx / np.linalg.norm(tx, axis=1, keepdims=True)
    rx_dir = rx / np.linalg.norm(rx, axis=1, keepdims=True)
    spectrum = k * (tx_dir[:, None, :] + rx_dir[None, :, :])[valid.T]
    step = np.broadcast_to(2 * np.pi / np.asarray(roi_lengths, dtype=float), (dim,))
    boxes = np.unique(np.rint(spectrum / step).astype(np.int64), axis=0)
    halfwidth = np.ceil(2.*k / step + .5).astype(int)
    lattice = np.stack(np.meshgrid(*(np.arange(-n, n+1) for n in halfwidth), indexing="ij"), axis=-1)
    closest = np.maximum(abs(lattice) - .5, 0) * step
    ambient = int(np.count_nonzero(np.linalg.norm(closest, axis=-1) <= 2.*k * (1.+1e-12)))
    centered = spectrum - np.mean(spectrum, axis=0)
    angular_spreads = np.linalg.svd(centered, compute_uv=False) / np.sqrt(len(spectrum))
    return dict(q=spectrum, bins=boxes, step=step, occupied=int(len(boxes)),
                occupied_measure=float(len(boxes) * np.prod(step)),
                occupied_per_row=float(len(boxes) / len(spectrum)), ambient_bins=ambient,
                coverage_fraction=float(len(boxes) / ambient), q_rms_spread=angular_spreads)


def realified_spectrum(born_rows, sigma):
    """Singular values of the real-material map with unit real-component noise."""
    whitened = np.sqrt(2.) * np.asarray(born_rows) / sigma
    return np.linalg.svd(np.vstack((whitened.real, whitened.imag)), compute_uv=False)
