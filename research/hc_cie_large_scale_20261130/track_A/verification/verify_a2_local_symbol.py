"""Audit the interior Helmholtz stencil and follow up on the paired A2 prediction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import jv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from large_data import DOMAIN_SIZE, _atomic_json
from large_helmholtz import _components


METHODS = ("helmholtz5", "helmholtz9")
REFERENCE_VIEWS = ((6, 96, 2), (6, 128, 2), (6, 128, 0), (6, 96, 7))
FOLLOWUP_GRIDS = ((8, 128), (10, 160))
CAVITIES = (2, 10)


def load_rows(roots):
    rows = {}
    for root in roots:
        for path in sorted((root/"rows").glob("large_main_*__helmholtz[59].json")):
            row = json.loads(path.read_text(encoding="utf-8"))
            obs = row["observation"]
            key = (obs["scale"], obs["side"], obs["index"], row["method"])
            if key in rows and rows[key] != row:
                raise ValueError(f"Conflicting A2 receipts for {key}")
            rows[key] = row
    return rows


def paired_rows(rows, view):
    pair = [rows.get((*view, method)) for method in METHODS]
    if any(row is None for row in pair):
        return None
    if any(pair[0][key] != pair[1][key] for key in ("observation", "hardware", "contract")):
        raise ValueError(f"A2 observation or solver contract differs for {view}")
    return pair


def iteration_receipt(row):
    cold = row.get("cold")
    if cold is None:
        return dict(status=row["status"])
    return dict(status=row["status"],
                max_steps=[max(cold[d]["iterations"]) for d in ("forward", "adjoint")],
                qualified_rhs=[cold[d]["qualified_rhs"] for d in ("forward", "adjoint")])


def audit_symbol(pair):
    obs = pair[0]["observation"]
    scale, side = obs["scale"], obs["side"]
    material_peak = obs["material_discrete_peak"]
    size, h = DOMAIN_SIZE, DOMAIN_SIZE/side
    k, radius = 2*np.pi*scale/size, h/np.sqrt(np.pi)
    ka = k*radius
    cell_factor = 2*jv(1, ka)/ka
    k_internal = np.sqrt(k*k*(1+cell_factor*material_peak)-1/size**2)
    center = side//2
    cells = np.arange(side)-center
    center_index = center*side+center
    cell_k = k_internal*h
    material = np.full(side**2, material_peak)
    result = dict(case=obs["id"], side=side, peak=material_peak, cell_k=cell_k,
                  cells_per_internal_wavelength=2*np.pi/cell_k, methods={})
    for order, method, row in zip((2, 4), METHODS, pair, strict=True):
        background, interior = _components((side, side), material, k, size, radius, order)
        method_result = iteration_receipt(row)
        tests = []
        for angle in (0, 45):
            theta = np.deg2rad(angle)
            sx, sy = cell_k*np.array([np.cos(theta), np.sin(theta)])
            u = np.sin(np.array([sx, sy])/2)**2
            sigma = 4*np.sum(u+u**2/3 if order == 4 else u)/h**2
            plane_wave = np.exp(1j*(sx*cells[None, :]+sy*cells[:, None])).ravel()
            background_symbol = (k+1j/size)**2-sigma
            interior_symbol = background_symbol+cell_factor*k**2*material_peak
            defects = [abs((matrix@plane_wave)[center_index]-symbol)/max(1., abs(symbol))
                       for matrix, symbol in ((background, background_symbol), (interior, interior_symbol))]
            tests.append(dict(angle_degrees=angle, fraction_below_continuous=1-sigma/k_internal**2,
                              max_symbol_relative_defect=max(defects)))
        method_result["angles"] = tests
        result["methods"][method] = method_result
    return result


def followup(rows):
    for scale, side in FOLLOWUP_GRIDS:
        cases = []
        for index in CAVITIES:
            pair = paired_rows(rows, (scale, side, index))
            rec = dict(index=index, iteration_ratio=None)
            if pair:
                rec["methods"] = runs = {m: iteration_receipt(r) for m, r in zip(METHODS, pair, strict=True)}
                rec["peak"] = pair[0]["observation"]["material_discrete_peak"]
                if all("max_steps" in row for row in runs.values()):
                    step5, step9 = (sum(runs[m]["max_steps"]) for m in METHODS)
                    rec["iteration_ratio"] = step5/step9 if step9 else None
            cases.append(rec)
        high, low = (r["iteration_ratio"] for r in cases)
        yield dict(scale=scale, side=side, cases=cases,
                   high_peak_ratio_larger=(high > low if high is not None and low is not None else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a2", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = load_rows(args.a2)
    audits = []
    for view in REFERENCE_VIEWS:
        pair = paired_rows(rows, view)
        if pair is None:
            parser.error(f"The 6-wavelength receipts are required to audit {view}")
        audits.append(audit_symbol(pair))
    defect = max(angle["max_symbol_relative_defect"] for entry in audits
                 for method in entry["methods"].values() for angle in method["angles"])
    if defect >= 1e-10:
        raise RuntimeError(f"Interior stencil does not match its symbol: {defect:.3e}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(args.out, dict(max_symbol_relative_defect=defect, local_stencil=audits,
                                cavity_prediction=list(followup(rows))))
    print(f"Wrote {args.out} with maximum stencil-symbol defect {defect:.3e}")


if __name__ == "__main__":
    main()
