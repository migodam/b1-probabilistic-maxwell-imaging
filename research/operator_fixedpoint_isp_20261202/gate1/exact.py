"""Independent original-frequency support solve and distorted-Born linearization."""
import sys
import numpy as np
from scipy.linalg import lu_factor, lu_solve

from prepare import DIR3
sys.path.insert(0, str(DIR3))
from physics_contract import VolumeGreen, dense_block


def norm2(x):
    return float(np.vdot(x, x).real)


class Ports:
    def __init__(self, arrays):
        self.arrays = arrays
        self.B, self.S, self.Y = (arrays[key] for key in ("B", "S", "Y"))
        self.mask = arrays["mask"]
        self.shape = tuple(arrays["shape"])
        self.loss = float(arrays["loss"])
        self.z = 1 + 1j * self.loss
        self.upper = np.where(arrays.get("roi_mask", np.ones(len(self.B), bool)),
                              float(arrays["upper"]), 0.)
        self.volume = VolumeGreen(arrays["kernel0"], self.shape)
        self.scale = max(norm2(self.Y), 1e-30)
        self.delta = float(arrays["delta"])

    def receive(self, current):
        return np.where(self.mask, self.S @ current, 0)

    def back(self, error):
        return self.S.conj().T @ np.where(self.mask, error, 0)

    def forward(self, m, *, tangent=False, incident=None):
        """Current equation on exact nonzero support, with a separate full-grid residual."""
        e = self.B if incident is None else incident
        chi = self.z * m
        active = np.flatnonzero(chi)
        current = np.zeros_like(e)
        total = e
        effective = self.S if tangent else None
        if len(active):
            values = chi[active]
            g = dense_block(self.volume.kernel, self.shape, active)
            system = np.asfortranarray(-values[:, None] * g)
            system[np.diag_indices(len(active))] += 1
            factor = lu_factor(system, overwrite_a=True, check_finite=False)
            current[active] = lu_solve(factor, values[:, None] * e[active], check_finite=False)
            total = e + self.volume.apply(current)
            if tangent:
                temp = lu_solve(factor, self.S[:, active].T.copy(), trans=1, check_finite=False)
                extension = np.zeros((len(chi), len(self.S)), dtype=np.complex128)
                extension[active] = values[:, None] * temp
                effective = self.S + self.volume.adjoint(extension.conj()).conj().T
        state_residual = current - chi[:, None] * total
        error = float(np.max(np.linalg.norm(state_residual, axis=0) /
                             np.maximum(np.linalg.norm(chi[:, None] * e, axis=0), 1e-30)))
        return current, total, effective, error
