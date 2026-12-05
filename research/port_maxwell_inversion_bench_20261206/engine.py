"""Count physical RHS and recycle the exact reciprocal DBIM tangent."""
from types import MethodType
from time import perf_counter

import numpy as np


def meter(block):
    """The native per-call Green counts are retained alongside actual RHS counts."""
    physical = getattr(block, "reference", block)
    apply = physical._apply_green

    def counted(self, value, adjoint):
        direction = "adjoint" if adjoint else "forward"
        key = f"green_{direction}_rhs"
        self.counts[key] = self.counts.get(key, 0) + (1 if value.ndim == 1 else value.shape[1])
        start = perf_counter()
        result = apply(value, adjoint)
        clock = f"green_{direction}_seconds"
        self.counts[clock] = self.counts.get(clock, 0.0) + perf_counter() - start
        return result

    physical._apply_green = MethodType(counted, physical)
    return physical


def reciprocal_tangent(block):
    """Use L = kappa E^T for symmetric G and reciprocal launch/receive maps."""
    physical = getattr(block, "reference", block)
    transpose_source = physical.B.T
    denom = np.vdot(transpose_source, transpose_source)
    if not physical.manifest.reciprocal or denom == 0:
        raise ValueError("The reciprocal tangent requires nonzero reciprocal port modes.")
    kappa = np.vdot(transpose_source, physical.S_rx) / denom
    error = np.linalg.norm(physical.S_rx - kappa * transpose_source) / np.linalg.norm(physical.S_rx)
    green = physical.dense_G()
    symmetry = np.linalg.norm(green - green.T) / np.linalg.norm(green)
    if max(error, symmetry) > 5e-13 or physical.material_map is not None:
        raise ValueError("The reciprocal chart is not valid for these discrete operators.")

    def tangent(self, chi, state=None):
        self.counts["receiver_calls"] += 1
        state = self._state(chi, state)
        if state.X.ndim != 1:
            raise ValueError("The reciprocal tangent only applies to diagonal TM contrast.")
        self.counts["receiver_adjoint_rhs_reused"] = self.counts.get(
            "receiver_adjoint_rhs_reused", 0
        ) + self.S_rx.shape[0]
        return kappa * state.E.T

    physical.tangent_receiver_matrix = MethodType(tangent, physical)
    return {"port_transpose_relative": float(error), "green_transpose_relative": float(symmetry)}
