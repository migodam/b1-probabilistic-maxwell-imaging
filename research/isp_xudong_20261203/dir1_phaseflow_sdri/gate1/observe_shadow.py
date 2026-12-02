"""Offline readout of illumination depth in the frozen legal total observations."""

import json
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from inputs import HERE, cases, load_bands
from features import build_grid


def count_edges(field, edges, cutoff):
    if len(edges) == 0:
        return 0
    return int(np.count_nonzero(np.min(field.ravel()[edges], axis=1) < cutoff))


def main():
    wall, cpu = perf_counter(), process_time()
    result = []
    with threadpool_limits(limits=1, user_api="blas"):
        for case in cases():
            grid = build_grid(case, list(load_bands(case)))
            observed = (grid.values + grid.reference) / grid.scales
            amplitude = abs(observed)
            valid = amplitude[grid.mask]
            bands = [dict(name=label, minimum=float(amplitude[f][grid.mask[f]].min()),
                          dark_ports=int(np.count_nonzero(amplitude[f][grid.mask[f]] < .05)),
                          training_ports=int(grid.mask[f].sum()))
                     for f, label in enumerate(case["bands"])]
            result.append(dict(case=case["id"], minimum=float(valid.min()),
                               tenth_percentile=float(np.quantile(valid, .1)),
                               dark_ports=int(np.sum(valid < .05)), total_ports=len(valid),
                               dark_angular_edges=count_edges(amplitude, grid.edges.angular, .05),
                               angular_edges=len(grid.edges.angular),
                               dark_frequency_edges=count_edges(amplitude, grid.edges.frequency, .05),
                               frequency_edges=len(grid.edges.frequency), bands=bands))
    path = HERE / "observed_shadow.json"
    path.write_text(json.dumps(dict(definition="absolute total field normalized by each training source median",
                                    threshold=.05, rows=result, wall_s=perf_counter()-wall,
                                    cpu_s=process_time()-cpu), indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
