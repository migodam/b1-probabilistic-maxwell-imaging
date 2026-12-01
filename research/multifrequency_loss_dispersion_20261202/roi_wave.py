"""Eliminate the unchanged exterior of the inverse rectangle exactly."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


class WindowWave:
    """Schur complement of the same FDFD system with contrast supported on ids."""

    def __init__(self, full, ids):
        self.ids = np.asarray(ids, int)
        if self.ids.ndim != 1 or not self.ids.size or np.any(np.diff(self.ids) <= 0):
            raise ValueError("Window indices must be unique and sorted")
        self.outside = np.flatnonzero(~np.isin(np.arange(full.n), ids))
        outside = self.outside
        a = full._background
        oi = a[outside][:, ids].tocsc()
        exterior = splu(a[outside][:, outside].tocsc())
        boundary = np.flatnonzero(np.diff(oi.indptr))
        bridge = oi[:, boundary]
        inner_correction = np.empty((len(boundary), len(boundary)), complex)
        self.receiver = full.receivers[:, ids].toarray().astype(complex)
        receiver_out = full.receivers[:, outside]
        for start in range(0, len(boundary), 24):
            columns = slice(start, start+24)
            transfer = exterior.solve(bridge[:, columns].toarray())
            inner_correction[:, columns] = bridge.T @ transfer
            self.receiver[:, boundary[columns]] -= receiver_out @ transfer
        self._background = a[ids][:, ids].tocsc() - sparse.csc_matrix(
            (inner_correction.ravel(), (np.repeat(boundary, len(boundary)), np.tile(boundary, len(boundary)))),
            shape=(len(ids), len(ids)))
        self._mass_k2 = full._mass_k2[ids]
        self._background_lu = None
        self.incident = full.incident[ids]
        self.full = full

    def solve(self, q, *, source_indices=None, receiver_indices=None, derivative_indices=None):
        q = np.asarray(q, complex).reshape(-1)
        if q.size != self.full.n or np.any(q[self.outside]):
            raise ValueError("Contrast must use the full wave grid and vanish outside the window")
        src = slice(None) if source_indices is None else source_indices
        rec = slice(None) if receiver_indices is None else receiver_indices
        incident = self.incident[:, src]
        receiver = self.receiver[rec, :]
        perturbation = self._mass_k2 * q[self.ids]
        if np.any(perturbation):
            factor = splu(self._background-sparse.diags(perturbation, format="csc"))
            scattered = factor.solve(perturbation[:, None]*incident)
        else:
            factor = None
            scattered = np.zeros_like(incident)
        data = receiver @ scattered
        total = incident + scattered
        tangent = None
        if derivative_indices is not None:
            at = np.searchsorted(self.ids, derivative_indices)
            if np.any(at >= self.ids.size) or np.any(self.ids[at] != derivative_indices):
                raise ValueError("Derivative nodes must lie inside the window")
            if factor is None:
                if self._background_lu is None:
                    self._background_lu = splu(self._background)
                factor = self._background_lu
            receiver_field = factor.solve(receiver.T, trans="T")[at]
            tangent = np.einsum("jr,js,j->rsj", receiver_field, total[at], self._mass_k2[at])
        return data, total, tangent


if __name__ == "__main__":
    import json
    from time import process_time

    from design import ImageBasis, TRAIN_R, TRAIN_S, fractions, make_waves, material

    rows = []
    for wave in make_waves(frequencies=(.5,1.2,3.)):
        ids = ImageBasis(wave).ids
        q = material(wave.f_ghz,.15,2.4) @ fractions(wave,"multibody_3p5l")
        start = process_time()
        window = WindowWave(wave, ids)
        setup = process_time()-start
        results = []
        for op in (wave, window):
            start = process_time()
            data, _, tangent = op.solve(q, source_indices=TRAIN_S, receiver_indices=TRAIN_R,
                                         derivative_indices=ids)
            results.append((data,tangent, process_time()-start))
        errors = [float(np.linalg.norm(results[0][i]-results[1][i])/np.linalg.norm(results[0][i]))
                  for i in (0,1)]
        assert max(errors) < 1e-11
        rows.append({"f_ghz":wave.f_ghz,"setup_cpu_s":setup,"full_cpu_s":results[0][2],
                     "window_cpu_s":results[1][2],"port_rel":errors[0],"tangent_rel":errors[1]})
    print(json.dumps(rows,indent=2))
