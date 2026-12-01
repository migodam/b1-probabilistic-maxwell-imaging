"""Check the matched current spaces and source-wise PR with public fixtures."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import torch

from audit_edit_dictionary import fixture
from controls_track3 import _Auxiliary
from gpu_solver import TorchPorts
from physics_avl_cie import current_step


class SourceSpace:
    def __init__(self, space, source, sources):
        self.space, self.source, self.sources = space, source, sources

    def embed(self, column):
        out = column.new_zeros((column.shape[0], self.sources))
        out[:, self.source:self.source + 1] = column
        return out

    def select(self, matrix):
        return matrix[:, self.source:self.source + 1]

    def apply(self, coefficients):
        return self.select(self.space.apply(self.embed(coefficients)))

    def adjoint(self, current):
        return self.select(self.space.adjoint(self.embed(current)))


def verify_current_spaces(case, context):
    rng = np.random.default_rng(77932)
    result = []
    for stage, _ in enumerate(context.modes):
        hard, soft = context.space(stage, False), context.space(stage, True)
        rows = len(hard.frequencies)
        eta_rows = max(context.ranks)
        coords = torch.tensor(rng.normal(size=(rows + eta_rows, case.ns)) +
                              1j*rng.normal(size=(rows + eta_rows, case.ns)))
        gamma, eta = coords[:rows], coords[rows:]
        dark = hard.apply(gamma)
        release = soft.apply(coords)
        target = dark.clone()
        errors = []
        for columns, basis in context.groups:
            errors.append(float(np.max(np.abs(basis.conj().T @ dark.numpy()[:, columns]))))
            target[:, columns] += torch.from_numpy(basis @ eta.numpy()[:basis.shape[1], columns])
        assert max(errors) < 1e-12
        torch.testing.assert_close(target, release, rtol=1e-12, atol=1e-12)
        witness = torch.ones_like(dark) + .5j * dark
        output = torch.vdot(release.ravel(), witness.ravel())
        adjoint = torch.vdot(coords.ravel(), soft.adjoint(witness).ravel())
        assert abs(output - adjoint) < 1e-11
        if context.has_roi:
            assert not torch.count_nonzero(release[~context.roi[:, 0]])
        result.append(dict(stage=stage, raw_fourier_rows=rows, rank=context.ranks,
                           hard_visible_leakage=max(errors),
                           soft_adjoint_defect=float(abs(output - adjoint)),
                           soft_visible_effect=float(torch.linalg.vector_norm(release-dark))))
    return result


def verify_pr(case, context):
    results = []
    material = torch.as_tensor(1.55 + 4. * np.abs(case.centers[:, 0]), dtype=torch.float64)
    material = material * context.roi[:, 0]
    for family, soft, beta in (("hard", False, 6.), ("soft", True, 6.), ("NIE", False, 2.)):
        space = context.space(1, soft)
        cfg = dict(beta=beta, greens=context.green0, sourcewise=True)
        batch = partial(current_step, **cfg, ports=context.ports, space=space, wd=context.wd,
                        weights=context.ws)
        individual = []
        for source in range(case.ns):
            source_space = SourceSpace(space, source, case.ns)
            s = slice(source, source+1)
            ports = TorchPorts(case.S, case.Y[:, s], case.mask[:, s], Counter())
            individual.append(partial(current_step, **cfg, ports=ports, space=source_space,
                                      wd=ports.wd, weights=context.ws[s]))
        j = context.determined.clone()
        e = context.B + context.green0.apply(j)
        g = d = None
        data = []
        for step in range(3):
            simultaneous = batch(j, e, material, g, d)
            independent = [forward(j[:, i:i+1], e[:, i:i+1], material,
                                   None if g is None else g[:, i:i+1],
                                   None if d is None else d[:, i:i+1])
                           for i, forward in enumerate(individual)]
            errors = []
            for position, whole in enumerate(simultaneous):
                merged = torch.cat([one[position] for one in independent], dim=0 if position == 4 else 1)
                torch.testing.assert_close(whole, merged, rtol=2e-12, atol=2e-12)
                errors.append(float(torch.max(torch.abs(whole - merged))))
            data.append(dict(step=step+1, field_current_gradient_direction_and_length_abs_difference=errors))
            j, e, g, d, _ = simultaneous
        results.append(dict(family=family, beta=beta, sourcewise_steps=data))
    return results


def main():
    torch.set_num_threads(1)
    wall, cpu = perf_counter(), process_time()
    case = fixture()
    roi = (np.linalg.norm(case.centers, axis=1) <= .11)
    final = []
    inputs = (
        ("full", case),
        ("public_roi", replace(case, metadata={**case.metadata, "public_roi_mask": roi})),
    )
    for name, case in inputs:
        context = _Auxiliary(case, SimpleNamespace(counts=Counter()))
        final.append(dict(region=name, source_ranks=context.ranks, basis_hash=context.basis_digest,
                          spaces=verify_current_spaces(case, context), pr=verify_pr(case, context)))
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(dict(status="PASS", physical_inputs="synthetic public port fixture",
                                      results=final, wall_s=perf_counter()-wall, cpu_s=process_time()-cpu),
                                 indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
