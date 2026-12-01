"""Portable numerical extract of the frozen R8 Fresnel adapter.

Source: research/delegated/max_struct_r1/r8_worktree/research/
research_max_struct_r8/src/fresnel_adapter.py. Only the three acquisition
functions are needed. The original inverse model classes are omitted.
"""

from pathlib import Path

import numpy as np
from scipy.special import hankel1, jv


def load_file(path, frequency=2.0):
    a = np.loadtxt(path, comments="#")
    if a.ndim != 2 or a.shape[1] != 7 or not np.isfinite(a).all():
        raise ValueError("Original measurement file requires seven finite columns")
    a = a[np.isclose(a[:, 2], frequency)]
    if not len(a):
        raise ValueError("Requested physical GHz frequency absent")
    ns = 18 if "Foam" in Path(path).name else 36
    nr = 360 if ns == 18 else 72
    Y = np.full((nr, ns), np.nan + 1j * np.nan)
    I = Y.copy()
    for row in a:
        j, k = int(row[1]) - 1, int(row[0]) - 1
        if np.isfinite(Y[j, k]):
            raise ValueError("Duplicate actual measurement")
        Y[j, k] = np.conj((row[3] + 1j * row[4]) - (row[5] + 1j * row[6]))
        I[j, k] = np.conj(row[5] + 1j * row[6])
    return a, Y, I


def operators(centers, sources, receivers, h, k, dense=True):
    a = h / np.sqrt(np.pi)

    def external(d):
        return 0.5j * np.pi * k * a * jv(1, k * a) * hankel1(0, k * d)

    out = {}
    if dense:
        d = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
        np.fill_diagonal(d, 1.0)
        G = external(d)
        np.fill_diagonal(G, 0.5j * np.pi * k * a * hankel1(1, k * a) - 1)
        out["G"] = G
    return dict(
        **out,
        S=external(np.linalg.norm(receivers[:, None] - centers[None, :], axis=2)),
        radius=a,
        k=k,
    )


def incident_fit(I, sources, receivers, centers, k, order=2):
    """Outgoing source multipole fit on near-axis empty-target receivers.

    Fit m=-2..2 outgoing cylindrical harmonics centered at each transmitting horn.
    Symmetric measured transmit/receive pattern is NOT separated. Hence restrict
    to +/-30deg about opposite receiver (15deg at transmitting horn), reserve
    alternating angles, and report empty-field validation. This is a source-free
    Helmholtz continuation in the object region; receive-horn contamination is
    retained as an explicit model uncertainty, not a calibrated antenna solution.
    """
    ns = len(sources)
    E = np.zeros((len(centers), ns), complex)
    rows = []
    solutions = []
    for s in range(ns):
        axis = -sources[s] / np.linalg.norm(sources[s])
        normal = np.array([-axis[1], axis[0]])

        def basis(points):
            v = points - sources[s]
            dist = np.linalg.norm(v, axis=1)
            ang = np.arctan2(v @ normal, v @ axis)
            return np.array(
                [
                    0.25j * hankel1(abs(m), k * dist) * np.exp(1j * m * ang)
                    for m in range(-order, order + 1)
                ]
            ).T

        angle = np.arccos(
            np.clip(receivers @ axis / np.linalg.norm(receivers, axis=1), -1, 1)
        )
        ids = np.flatnonzero(np.isfinite(I[:, s]) & (angle <= np.pi / 6 + 1e-8))
        fit = ids[np.arange(len(ids)) % 3 != 0]
        val = ids[np.arange(len(ids)) % 3 == 0]
        B = basis(receivers)
        scale = np.linalg.norm(B[fit], axis=0)
        Z = B / scale
        # Tikhonov chooses unique minimum-coefficient continuation from calibration,
        # fixed 1e-4 relative singular cutoff; no material/heldout scattered tuning.
        u, q, vh = np.linalg.svd(Z[fit], full_matrices=False)
        cut = q > 1e-4 * q[0]
        coef = vh[cut].conj().T @ ((u[:, cut].conj().T @ I[fit, s]) / q[cut])
        E[:, s] = (basis(centers) / scale) @ coef
        solutions.append(coef / scale)
        pred = Z @ coef
        # Retain cylindrical comparator for independently held-out empty channels.
        opposite = np.argmax(receivers @ axis)
        base = I[opposite, s] / (
            0.25j * hankel1(0, k * np.linalg.norm(receivers[opposite] - sources[s]))
        )
        cyl = (
            0.25j
            * hankel1(0, k * np.linalg.norm(receivers - sources[s], axis=1))
            * base
        )
        rows.append(
            dict(
                source=s + 1,
                fit_channels=fit.tolist(),
                validation_channels=val.tolist(),
                rank=int(cut.sum()),
                fit_relative=float(
                    np.linalg.norm((pred - I[:, s])[fit]) / np.linalg.norm(I[fit, s])
                ),
                validation_relative=float(
                    np.linalg.norm((pred - I[:, s])[val]) / np.linalg.norm(I[val, s])
                ),
                cylindrical_validation_relative=float(
                    np.linalg.norm((cyl - I[:, s])[val]) / np.linalg.norm(I[val, s])
                ),
                extrapolation_norm_ratio=float(
                    np.linalg.norm(E[:, s])
                    / max(
                        np.linalg.norm(
                            0.25j
                            * hankel1(
                                0, k * np.linalg.norm(centers - sources[s], axis=1)
                            )
                            * base
                        ),
                        1e-300,
                    )
                ),
            )
        )

    def evaluate(points, normals=None):
        result = []
        from scipy.special import h1vp

        for s, coef in enumerate(solutions):
            axis = -sources[s] / np.linalg.norm(sources[s])
            normal = np.array([-axis[1], axis[0]])
            v = np.asarray(points) - sources[s]
            dist = np.linalg.norm(v, axis=1)
            unit = v / dist[:, None]
            ang = np.arctan2(v @ normal, v @ axis)
            modes = np.arange(-order, order + 1)
            H = hankel1(abs(modes)[None, :], k * dist[:, None])
            phase = np.exp(1j * ang[:, None] * modes)
            B = 0.25j * H * phase
            if normals is not None:
                dr = np.sum(unit * normals, axis=1)
                tangent = np.c_[-unit[:, 1], unit[:, 0]]
                dt = np.sum(tangent * normals, axis=1) / dist
                B = (
                    0.25j
                    * phase
                    * (
                        k * h1vp(abs(modes)[None, :], k * dist[:, None]) * dr[:, None]
                        + 1j * modes * H * dt[:, None]
                    )
                )
            result.append(B @ coef)
        return np.stack(result, axis=1)

    return E, rows, evaluate
