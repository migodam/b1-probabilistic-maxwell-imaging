"""Reproduce the synthetic small-grid PML, continuum order and cell quadrature checks."""
import json
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from fine_forward import FineTM, _square_quadrature, grid_xy
from nine_point import NinePointTM, _stretched_stiffness
from nine_point_audit import points, relative

FREQ = 1e9*np.array([.50, .78, 1.18, 1.90, 3.00])


def warmed_short_boundary():
    n, side = 32, .18
    sources, receivers = points(.143, 12, .18), points(.137, 24, .67)
    configurations = {
        "default_74": {},
        "short_58": {"pml_gap_m": .017, "pml_thickness_m": .055, "pml_round_trip": 1e-4},
    }
    models = {key: NinePointTM(n, side, FREQ, sources, receivers, **opts)
              for key, opts in configurations.items()}
    x, y = (grid_xy(n, side)-[.005,-.012]).transpose(2,0,1)
    radius = np.hypot(.95*x, 1.05*y)
    support = ((radius>.044)&(radius<.063)&(np.arctan2(y,x)>.13))|(
        np.hypot(x+.015,y+.006)<.019)
    eps_bands = [3+support*(4.2+1j*.42/(2*np.pi*f*8.8541878188e-12)) for f in FREQ]
    differences = []
    for i, eps in enumerate(eps_bands):
        default, short = [model.solve(i, eps, derivative=True) for model in models.values()]
        errors = [relative(trial, expected) for trial, expected in zip(short, default)]
        differences.append(dict(zip(("port", "total_field", "jacobian"), errors)))
    timings = {}
    for key, model in models.items():
        modes = {}
        for derivative in (False, True):
            mode = ("port_field_jacobian" if derivative else "port_and_field")
            rows = []
            for repeat in range(20):
                begin_wall, begin_cpu = perf_counter(), process_time()
                for i, eps in enumerate(eps_bands):
                    model.solve(i, eps, derivative=derivative)
                rows.append({"wall_s": perf_counter()-begin_wall, "cpu_s": process_time()-begin_cpu})
            modes[mode] = {
                "samples": rows,
                "median_wall_s": np.median([r["wall_s"] for r in rows]),
                "median_cpu_s": np.median([r["cpu_s"] for r in rows]),
            }
            print(key, mode, modes[mode]["median_wall_s"], modes[mode]["median_cpu_s"], flush=True)
        timings[key] = modes
    return {"n": n, "frequencies_ghz": FREQ/1e9, "source_count": 12, "receiver_count": 24,
            "short_vs_default_relative_l2": differences,
            "boundary_configurations": configurations, "timings_20_warm_repeats": timings}


def fine_quadrature():
    n, side = 96, .18
    sources, receivers = points(.143, 12, 0), points(.137, 24, .3)
    eps = np.array([7,7,7,7,7])+1j*np.array([5,4,3,2,1])
    x,y = (grid_xy(n, side)-[.002,.001]).transpose(2,0,1)
    radius = np.hypot(.95*x, 1.1*y)
    shape = (radius>.042)&(radius<.071)
    bg = 3.024+.01j
    maps = bg + shape*(eps[:,None,None]-bg)
    model = FineTM(n, side, FREQ, sources, receivers, bg)
    t0 = perf_counter()
    result = model.forward(maps, return_fields=True)
    fast = perf_counter()-t0
    t0 = perf_counter()
    model.forward(maps)
    warm = perf_counter()-t0
    with patch("fine_forward.cell_integral", _square_quadrature):
        exact_model = FineTM(n, side, FREQ, sources, receivers, bg)
        t0 = perf_counter()
        exact = exact_model.forward(maps, return_fields=True)
        slow = perf_counter()-t0
    errors = [[relative(a,b) for a,b in zip(fast_fields, full_fields)]
              for fast_fields, full_fields in zip(result, exact)]
    return {"frequencies_ghz": FREQ/1e9, "n": n,
            "port_relative_delta": errors[0], "interior_relative_delta": errors[1],
            "fast_cold_wall_s": fast, "fast_warm_wall_s": warm, "full_quadrature_cold_wall_s": slow,
            "fast_linear_audit": model.last_audit, "full_linear_audit": exact_model.last_audit}


def smooth_complex_order():
    """The compact fourth-order statement tested away from material jumps/PML."""
    rows = []
    for n in (15, 31, 63, 127):
        h = 1/(n+1)
        a, b, c = np.pi, 2*np.pi, np.pi
        axis = np.arange(1,n+1)*h
        x,y = np.meshgrid(axis,axis)
        u = np.sin(a*x)*np.sin(b*y)
        ux = a*np.cos(a*x)*np.sin(b*y)
        uy = b*np.sin(a*x)*np.cos(b*y)
        wave_eigenvalue = a*a+b*b
        variable = (12+2j)*np.cos(c*x)*np.cos(c*y)
        q = 90+18j+variable
        qx = -(12+2j)*c*np.sin(c*x)*np.cos(c*y)
        qy = -(12+2j)*c*np.cos(c*x)*np.sin(c*y)
        f = (wave_eigenvalue-q)*u
        lap_f = -wave_eigenvalue*f + 2*c*c*variable*u - 2*(qx*ux+qy*uy)
        # Unit design round-trip switches stretch off for exact Dirichlet boundaries.
        stiffness, _ = _stretched_stiffness(axis, h, np.sqrt(90+18j), .5, 1.)
        corr = (1+h*h*q/12).ravel()
        operator = stiffness-diags(h*h*q.ravel()/corr, format="csc")
        computed = splu(operator).solve(h*h*(f+h*h*lap_f/12).ravel())/corr
        error = relative(computed, u.ravel())
        row = {"n": n, "h": h, "relative_field_l2": error}
        if rows:
            row["doubling_order"] = float(np.log2(rows[-1]["relative_field_l2"]/error))
        rows.append(row)
    return rows


if __name__ == "__main__":
    output = {"smooth_complex_manufactured": smooth_complex_order(),
              "independent_fine_quadrature": fine_quadrature(),
              "small_grid_pml": warmed_short_boundary()}
    Path("nine_point_small_audit.json").write_text(json.dumps(
        output, indent=2, default=lambda a:a.tolist())+"\n")
