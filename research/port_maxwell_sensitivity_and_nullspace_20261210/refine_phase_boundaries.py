"""Use fresh paid fits to bracket transitions seen on the seven frozen phase samples."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

from phase_sweep import (AMPS, EVIDENCE, METHODS, OLD, OUT, PHASES, WINDOWS,
                         _init_worker, _job_path, _run_endpoint, _score_endpoint, _table)

import numpy as np


@dataclass(frozen=True)
class Criterion:
    window: str
    amplitude: float
    method: str
    target: float | None

    @property
    def windows(self):
        return (self.window,) if self.target is not None else ("closed75", self.window)

    def group(self, phase):
        return [(window, phase, self.amplitude, self.method, index)
                for window in self.windows for index in range(6)]

    def margin(self, errors, phase):
        medians = [np.median([errors[w, phase, self.amplitude, self.method, i] for i in range(6)])
                   for w in self.windows]
        return medians[0] - medians[1] if self.target is None else medians[0] - self.target

    def identity(self):
        return dict(test="Rel_L2_gate" if self.target is not None else "closed75_minus_open",
                    window=self.window, method=self.method, amplitude_bound_frac=self.amplitude,
                    threshold_rell2=self.target)


@dataclass
class Crossing:
    criterion: Criterion
    coarse_low: float
    coarse_high: float
    low: float
    high: float
    low_margin: float
    high_margin: float


def original_materials():
    result = {}
    for window, (geometry, _) in WINDOWS.items():
        with np.load(OLD / geometry / "sealed.npz", allow_pickle=False) as source:
            result[window] = source["truth"].reshape(6, -1)
    return result


def read_error(out, job, materials):
    path = _job_path(out, job)
    with np.load(path, allow_pickle=False) as fit:
        stats = json.loads(fit["receipt"].item())
        paid = stats["prefix_time"] if stats["prefix_fallback"] else stats["seconds"]
        if not stats["in_budget"] or paid > 12.:
            raise RuntimeError(f"No admissible material endpoint: {path}")
        window, phase, amplitude, method, index = job
        assert (stats["window"], stats["phase_bound_deg"], stats["amplitude_bound_frac"],
                stats["method"], stats["index"]) == (window, phase, amplitude, method, index)
        truth = materials[window][index]
        return float(np.linalg.norm(fit["x"].ravel()-truth) / np.linalg.norm(truth))


def characterize(out, evidence, workers):
    materials = original_materials()
    coarse = list(product(WINDOWS, PHASES, AMPS, METHODS, range(6)))
    errors = {job: read_error(out, job, materials) for job in coarse}
    gates = [Criterion(*item) for item in product(WINDOWS, AMPS, METHODS, (.45, .50))]
    comparisons = [Criterion(*item, None) for item in product(("near75", "near80"), AMPS, METHODS)]
    roots = []
    for criterion in gates + comparisons:
        for low, high in zip(PHASES, PHASES[1:]):
            lo = criterion.margin(errors, low)
            hi = criterion.margin(errors, high)
            if (lo <= 0.) != (hi <= 0.):
                roots.append(Crossing(criterion, low, high, low, high, lo, hi))
    print(f"{len(roots)} coarse transitions; starting paired fits at their midpoints", flush=True)
    tolerance = .03125
    added = set()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        while work := [item for item in roots if item.high - item.low > tolerance]:
            mids = [(item, (item.low + item.high) / 2.) for item in work]
            todo = {job for item, phase in mids for job in item.criterion.group(phase) if job not in errors}
            runs = {pool.submit(_run_endpoint, out, job): job for job in sorted(todo)
                    if not _job_path(out, job).is_file()}
            for future in as_completed(runs):
                future.result()
            for job in todo:
                errors[job] = read_error(out, job, materials)
                added.add(job)
            for item, phase in mids:
                margin = item.criterion.margin(errors, phase)
                if (item.low_margin <= 0.) == (margin <= 0.):
                    item.low, item.low_margin = phase, margin
                else:
                    item.high, item.high_margin = phase, margin
            print(f"{len(todo)} additional endpoints checked; {len(added)} unique so far", flush=True)

    crossing_rows = [dict(
        **item.criterion.identity(), precursor_lo_deg=item.coarse_low, precursor_hi_deg=item.coarse_high,
        bracket_lo_deg=item.low, bracket_hi_deg=item.high, bracket_width_deg=item.high-item.low,
        margin_lo=item.low_margin, margin_hi=item.high_margin, left_nonpositive=item.low_margin <= 0,
    ) for item in roots]
    _table(evidence / "phase_boundaries_measured.csv", crossing_rows)

    redlines = []
    for gate in gates:
        group_phases = sorted({p for w, p, a, m, i in errors
                               if (w, a, m) == (gate.window, gate.amplitude, gate.method)})
        points = [(phase, gate.margin(errors, phase)) for phase in group_phases]
        first_fail = next((i for i, (_, margin) in enumerate(points) if margin > 0.), len(points))
        prefix = points[first_fail-1][0] if first_fail > 0 else None
        first_bad = points[first_fail][0] if first_fail < len(points) else None
        largest = max((phase for phase, margin in points if margin <= 0.), default=None)
        last_grid = max((phase for phase, margin in points if phase in PHASES and margin <= 0.), default=None)
        redlines.append(dict(**gate.identity(), zero_rel_l2=points[0][1]+gate.target,
                             sampled_prefix_pass_deg=prefix, first_sample_failure_deg=first_bad,
                             maximum_passing_tested_deg=largest, maximum_passing_coarse_deg=last_grid,
                             n_sampled_angles=len(points),
                             reentry=largest is not None and first_bad is not None and largest > first_bad))
    _table(evidence / "phase_redlines_measured.csv", redlines)

    if added:
        # Scoring runs in fresh processes so no true materials enter the fit process.
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            scored = [future.result() for future in
                      [pool.submit(_score_endpoint, out, job) for job in sorted(added)]]
        if any(row["score_status"] != "scored" for row in scored):
            raise RuntimeError("At least one refined angle is missing a paid, scored endpoint")
        _table(evidence / "phase_refined_endpoints.csv", scored)
    print(f"{len(roots)} measured brackets; {len(added)} supplemental endpoints", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    characterize(args.out, args.evidence, args.workers)


if __name__ == "__main__":
    main()
