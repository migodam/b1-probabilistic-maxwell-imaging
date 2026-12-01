"""Recompute the frozen split, numeric observations and physical data receipts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from te_acquire import N, NOISE_LEVELS, geometry, save_json


def verify(data):
    with (data / "observations.csv").open(newline="") as stream:
        ledger = list(csv.DictReader(stream))
    expected = 16 * 2 * len(NOISE_LEVELS)
    assert len(ledger) == len({row["case_id"] for row in ledger}) == expected
    assert len(list((data / "train").glob("*.npz"))) == expected
    theta, rx_xy, rx_pol, fit_ports, unseen_tx, unseen_rx = geometry()
    public_keys = {
        "case_id", "object_id", "aperture", "obs", "theta", "rx_xy", "rx_pol",
        "tx_idx", "rx_idx", "tx_indices", "rx_indices", "n", "side", "k",
        "eps_min", "eps_max", "noise_level", "nominal_noise_level",
    }
    all_noise_errors = []
    case_families = {}
    strict_void_counts = {}
    interior_counts = {}
    audit_solve = []
    audit_gauss = []
    audit_grid_difference = []
    positive_mean = []
    for row in ledger:
        path = data / row["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        aperture, oid = row["aperture"], row["object_id"]
        tx, rx = fit_ports[aperture]
        unseen = np.ix_(unseen_rx, unseen_tx)
        assert not np.intersect1d(tx, unseen_tx).size
        assert not np.intersect1d(rx, unseen_rx).size
        with np.load(path, allow_pickle=False) as observed, np.load(data / "offline" / f"{oid}.npz", allow_pickle=False) as ref:
            assert set(observed.files) == public_keys
            assert np.all(np.isfinite(observed["obs"]))
            assert int(observed["n"]) == N
            assert int(observed["eps_min"]) == 1 and int(observed["eps_max"]) == 8
            assert np.array_equal(observed["tx_idx"], tx)
            assert np.array_equal(observed["rx_idx"], rx)
            assert np.array_equal(observed["theta"], theta[tx])
            assert np.array_equal(observed["rx_xy"], rx_xy[rx])
            assert np.array_equal(observed["rx_pol"], rx_pol[rx])
            assert np.array_equal(ref["obs_hold_clean"], ref["obs_clean"][unseen])
            view = np.ix_(rx, tx)
            clean = ref["obs_clean"][view]
            noise = float(observed["noise_level"])
            noise_direction = ref[f"noise_unit_{aperture}"][view]
            np.testing.assert_allclose(observed["obs"], clean + noise * noise_direction, rtol=2e-15, atol=2e-16)
            measured = np.linalg.norm(observed["obs"] - clean) / np.linalg.norm(clean)
            all_noise_errors.append(abs(measured - noise))
            assert np.max(ref["truth"]) <= 8 and np.min(ref["truth"]) >= 1
            case_families[oid] = str(ref["family"])
            strict_void_counts[oid] = int(ref["void_strict"].sum())
            interior_counts[oid] = int(ref["material_strict"].sum())
    assert len(case_families) == 16 and all(list(case_families.values()).count(name) == 4 for name in set(case_families.values()))
    assert max(all_noise_errors) < 1e-12
    assert min(strict_void_counts.values()) >= 1
    assert min(interior_counts.values()) >= 1
    for oid in case_families:
        meta = json.loads((data / "metadata" / f"{oid}.json").read_text())
        audit_solve.append(meta["fine_eligibility_relative_residual_max"])
        audit_gauss.append(meta["fine_gauss_flux_residual"])
        audit_grid_difference.extend(check["relative_port_difference"] for check in meta["convergence"])
        positive_mean.append(meta["positive_material_mean_eps_r"])
        with np.load(data / meta["staggered_field_path"], allow_pickle=False) as fields:
            assert fields["total_ex_staggered"].shape == (len(fields["y_mid"]), len(fields["x_nodes"]), len(theta))
            assert fields["total_ey_staggered"].shape == (len(fields["y_nodes"]), len(fields["x_mid"]), len(theta))
            assert np.all(np.isfinite(fields["total_ex_staggered"]))
            assert np.all(np.isfinite(fields["total_ey_staggered"]))
    assert len(audit_grid_difference) == 16
    return {
        "status": "PASS", "observation_ids_and_hashes_verified": len(ledger),
        "independent_object_count": len(case_families),
        "source_holdout_ids": unseen_tx.tolist(), "receiver_holdout_ids": unseen_rx.tolist(),
        "public_npz_keys": sorted(public_keys),
        "max_realized_noise_fraction_error": float(max(all_noise_errors)),
        "strict_cavity_cells_range": [min(strict_void_counts.values()), max(strict_void_counts.values())],
        "strict_material_cells_range": [min(interior_counts.values()), max(interior_counts.values())],
        "positive_material_mean_eps_r_range": [min(positive_mean), max(positive_mean)],
        "max_fine_source_residual": max(audit_solve), "max_fine_gauss_flux_residual": max(audit_gauss),
        "resolution_mismatch_min_median_max": [
            min(audit_grid_difference), float(np.median(audit_grid_difference)), max(audit_grid_difference)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    receipt = verify(args.data)
    save_json(args.data / "acquisition_audit.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
