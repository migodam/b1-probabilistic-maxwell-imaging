"""Apply the archived DBIM development grid floor to the frozen empty tangents."""

import argparse
import json
from pathlib import Path

from v7_scan import (
    ARTIFACT, EVIDENCE, MATERIAL_AMPLITUDE, SNRS, covariance_subspace, empty_fixture,
    geometry_kwargs, loaded_jacobian, spectrum_fields, svdvals, switch_gamma,
    switch_uncertainty_columns, threadpool_limits, v61_geometry, whiten, write_csv, z_to_s,
)
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ARTIFACT / "inverse")
    args = parser.parse_args()
    frozen = json.loads((args.work / "selection_frozen.json").read_text())
    designs = frozen["baselines"] + frozen["candidates"]
    records = []
    with threadpool_limits(limits=1):
        for design in designs:
            geometry = v61_geometry.Geometry(**geometry_kwargs(design["geometry"]))
            z, j_z = empty_fixture(geometry)
            s, j_s = z_to_s(z, j_z)
            codes = np.asarray(design["codes"])
            reactance = design["load"]["state_series_reactance_ohm_at_3ghz"]
            gamma = switch_gamma(codes, state_series_reactance_ohm_at_3ghz=reactance)
            _, tangent = loaded_jacobian(s, j_s, gamma)
            tangent *= MATERIAL_AMPLITUDE
            left, singular = covariance_subspace(switch_uncertainty_columns(s, codes, gamma))
            contract = json.loads((args.work / design["id"] / "contract.json").read_text())
            for snr in SNRS:
                conditions = [entry for entry in contract["conditions"].values() if entry["snr"] == snr]
                condition, = conditions
                sigma = condition["thermal_sigma"]
                floor = condition["model_sigma"]
                model_sigma = np.hypot(sigma, floor)
                row = {
                    "design_id": design["id"], "snr_db": snr,
                    "thermal_sigma": sigma, "development_model_sigma": floor,
                    "combined_isotropic_sigma": model_sigma,
                }
                for label, scale in (("trained_scan", sigma), ("postfreeze_with_grid_floor", model_sigma)):
                    spectrum_fields(
                        row, {}, label,
                        svdvals(whiten(tangent, left, singular, scale), check_finite=False),
                    )
                records.append(row)
    write_csv(EVIDENCE / "postfreeze_grid_floor.csv", records)


if __name__ == "__main__":
    main()
