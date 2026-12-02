"""Inspect archived BIE winners and timing prefixes against the revised spline guard."""

import argparse
import json
from pathlib import Path

import numpy as np

from observation import Observation
from shape_geometry import inspect, unpack


def inspect_selection(input_path, candidate_path, mode):
    observation = Observation.read(input_path, mode)
    with np.load(candidate_path, allow_pickle=False) as candidate:
        curves = unpack(candidate)
        _, parents, error = inspect(curves, observation.roi, observation.wavelength,
                                    epsilon_bounds=observation.epsilon_bounds)
        if error is None and not np.array_equal(parents, candidate['parent']):
            error = 'dense admissible geometry has different stored parent IDs'
    return error


def audit(archive, observations):
    reports = []
    for path in sorted(archive.glob('*/bie_*/trace.json')):
        alias, arm = path.parent.parent.name, path.parent.name
        mode = arm.rsplit('_', 1)[-1]
        receipt = json.loads(path.read_text())
        checks = {}
        prefix = receipt['prefixes']
        for row in prefix:
            serial = row['selected_audit']
            if serial is not None and serial not in checks:
                candidate_path = path.parent / 'candidates' / f'{serial:04d}.npz'
                checks[serial] = inspect_selection(observations / f'{alias}.npz', candidate_path, mode)
        reports.append(dict(alias=alias, arm=arm, terminal=receipt['selected_audit'],
                            admitted_geometry=checks,
                            prefixes=[dict(wall_budget_s=row['wall_budget_s'],
                                            selected_audit=row['selected_audit'],
                                            error=checks.get(row['selected_audit']))
                                      for row in prefix]))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('observations', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    results = audit(args.predictions, args.observations)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    problems = [row for row in results if row['admitted_geometry'].get(row['terminal'])]
    print(f'{len(results)} BIE arms checked; {len(problems)} terminal geometry flags')
    for row in problems:
        print(row['alias'], row['arm'], row['admitted_geometry'][row['terminal']])


if __name__ == '__main__':
    main()
