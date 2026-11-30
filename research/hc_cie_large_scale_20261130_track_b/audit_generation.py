"""Verify generation receipts and archive digests without opening private arrays."""
from __future__ import annotations

from collections import Counter
import json

from generate import DATA, HERE, RTOL, _atomic_json, digest, output_files, specs
from inputs import NOISE_LEVELS, public_path


def main():
    cohorts = {}
    public_files = set()
    grids_by_cohort = {}
    for role in ("pilot", "confirmation"):
        statuses = Counter()
        cpu_s = wall_s = 0.
        for spec in specs():
            if spec["role"] != role:
                continue
            oid = spec["object_id"]
            pair, truth, heldout, receipt_path = output_files(DATA, oid)
            receipt = json.loads(receipt_path.read_text())
            assert receipt["status"] == "QUALIFIED"
            assert receipt["threads_per_worker"] == 1
            for stage, grid in (("fine", spec["fine"]), ("coarse_reference", spec["coarse"])):
                physical = receipt[stage]
                actual = physical["per_source_relative_residual"]
                assert physical["qualified"] and physical["full_grid_side"] == grid
                assert physical["source_count"] == len(actual) == spec["tx"] + spec["hold"]
                assert all(0 <= r <= RTOL for r in actual)
            saved = receipt["artifacts"]
            assert digest(pair) == saved.get("paired", saved.get("online"))
            assert digest(truth) == saved["truth"] and digest(heldout) == saved["heldout"]
            for noise in NOISE_LEVELS:
                path = public_path(oid, noise)
                assert path.is_file()
                public_files.add(path.name)
                if "public_archive_sha256" in receipt:
                    assert digest(path) == receipt["public_archive_sha256"][path.name]
            grid_sizes = tuple(spec[key] for key in ("electrical", "coarse", "fine"))
            grids_by_cohort.setdefault(role, Counter())[grid_sizes] += 1
            statuses[receipt["status"]] += 1
            cpu_s += receipt["cpu_s"]
            wall_s += receipt["wall_s"]
        cohorts[role] = dict(qualification=dict(statuses), paid_generator_cpu_s=cpu_s,
                             sum_object_elapsed_wall_s=wall_s)
    assert public_files == {(file.name) for file in (DATA / "online").glob("*.npz")}
    failures = sorted((DATA / "failures").glob("*.json"))
    result = dict(status="PASS", original_state_relative_tolerance=RTOL, cohorts=cohorts,
                  role_sizes={role: [dict(electrical=key[0], coarse=key[1], fine=key[2], count=value)
                                     for key, value in sorted(groups.items())]
                              for role, groups in grids_by_cohort.items()},
                  online_archives=len(public_files), private_digests_checked=True,
                  private_material_or_field_arrays_opened=False,
                  failed_attempt_receipts=[str(p.relative_to(HERE)) for p in failures])
    _atomic_json(HERE / "GENERATION_RECEIPTS_AUDIT.json", result)
    print(json.dumps(dict(status=result["status"],
                          observations=result["online_archives"],
                          qualified={key: value["qualification"]["QUALIFIED"] for key, value in cohorts.items()})))


if __name__ == "__main__":
    main()
