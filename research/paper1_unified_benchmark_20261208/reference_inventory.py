"""Inspect and identify the read-only, independently qualified parent observations."""

from pathlib import Path
import csv
import json

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".artifacts" / HERE.name
WIDEBAND = ROOT / "research/port_maxwell_wideband_blind_20261208"
VECTOR_DIR = WIDEBAND / "em"
TE_DIR = WIDEBAND / "te"
TE_PARITY = ROOT / ".artifacts/port_maxwell_wideband_blind_20261208/te/parity"
V3 = ROOT / ".artifacts/port_maxwell_20261203/report_v3"
TE_CASES = ("TEWB01", "TEWB02", "TEWB04", "TEWB05", "TEWB07", "TEWB08")
TE_ALL = tuple(f"TEWB{i:02}" for i in range(1, 10))
TE_FREQS = (0.88, 1.00, 1.12, 1.18)
VECTOR_CASES = tuple(f"pmwb3d_blind_{i:02}" for i in range(6))
VECTOR_BLOCKS = ("T88", "T100", "T112", "H1", "H2")
SIGMA = 2e-4


def rms(value):
    return float(np.sqrt(np.mean(np.abs(value)**2)))


def archive_dict(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def qualification():
    te = json.loads((TE_DIR / "qualification.json").read_text())["object"]
    vector = json.loads((VECTOR_DIR / "qualified/qualification.json").read_text())
    return te, vector


def te_reference(case, frequency):
    if case not in TE_ALL or frequency not in TE_FREQS:
        raise ValueError(f"Unregistered TE reference {case}, {frequency}")
    fmt = f"n320_f{frequency:.2f}"
    paths = [TE_DIR / "reference" / f"{fmt}_{kind}.npz" for kind in ("empty", case)]
    vz = [archive_dict(p)["te"] for p in paths]
    return vz[0], vz[1] - vz[0], paths


def vector_reference(case, block, qualification_rows):
    report = qualification_rows[case]["blocks"][block]
    refs = report["comparisons"]["spectral"]["archives"]
    fine = VECTOR_DIR / "blind_data/reference" / refs[-1]
    record = archive_dict(fine)
    return record, fine


def load_registrations():
    path = ROOT / "research/experiment_handbook/OBSERVATIONS.csv"
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        return {row[2]: row for row in reader if len(row) >= 5 and row[0] in
                {"pmwb_te_tewb_blind_20261208", "pmwb_pec_vector_blind_20261208"}}


def audit_references():
    te, vector = qualification()
    registry = load_registrations()
    rows = []
    for case in TE_CASES:
        qual = te[case]["te"]
        if (qual["status"] != "qualified" or qual["partition_count"] != 14 or
                max(qual[k] for k in ("native_max_sigma", "vie_vs_reference_max_sigma", "vie_max_step_sigma")) > .25):
            raise RuntimeError(f"Ineligible TE reference {case}")
        for freq in TE_FREQS:
            zb, dz, paths = te_reference(case, freq)
            obs = f"pmwb2d_20261208_{case}_hzfv_f{freq:.2f}_n320"
            if registry[obs][4].split(":", 1)[0] != str(paths[-1].relative_to(ROOT)):
                raise RuntimeError(f"Inconsistent registration {obs}")
            if not all(np.isfinite(z).all() and np.allclose(z, z.T, atol=1e-10) for z in (zb, zb+dz)):
                raise RuntimeError(f"Invalid TE port array {case}, {freq}")
            rows.append(dict(physics="TE", mother=case, observation=obs, block=f"{freq:.2f}",
                             input=str(paths[1].relative_to(ROOT)), sigma=SIGMA,
                             max_reference_disagreement_sigma=max(qual["native_max_sigma"],
                                                                  qual["vie_vs_reference_max_sigma"],
                                                                  qual["vie_max_step_sigma"]),
                             disagreement_scope="maximum over mother material blocks",
                             used_for="H2" if freq == TE_FREQS[-1] else "train and disjoint H1 pairs"))
    for case in VECTOR_CASES:
        if not vector[case]["qualified"]:
            raise RuntimeError(f"Ineligible vector reference {case}")
        sealed = archive_dict(VECTOR_DIR / "qualified/sealed" / f"{case}.npz")
        for block in VECTOR_BLOCKS:
            q = vector[case]["blocks"][block]
            actual, path = vector_reference(case, block, vector)
            if not (q["qualified"] and q["strictly_passive"] and q["max_sigma"] <= .25
                    and np.array_equal(actual["z"], sealed[f"{block}_zb"])
                    and np.array_equal(actual["dz"], sealed[f"{block}_dz"])):
                raise RuntimeError(f"Vector reference failed qualification or packet equality {case} {block}")
            registered_ids = [key for key, row in registry.items() if row[4] == str(path.relative_to(ROOT))]
            if len(registered_ids) != 1:
                raise RuntimeError(f"Missing unambiguous observation ID for {path.name}")
            rows.append(dict(physics="3D", mother=case, observation=registered_ids[0], block=block,
                             input=str(path.relative_to(ROOT)), sigma=SIGMA,
                             max_reference_disagreement_sigma=q["max_sigma"], disagreement_scope="one block",
                             used_for=block if block.startswith("H") else "train"))
    return rows


def main():
    rows = audit_references()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "reference_inventory.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for kind in ("TE", "3D"):
        portion = [row for row in rows if row["physics"] == kind]
        n = len({row["mother"] for row in portion})
        max_delta = max(row["max_reference_disagreement_sigma"] for row in portion)
        print(f"{kind}: {n} materials, {len(portion)} reference records, {max_delta:.6f}σ max")


if __name__ == "__main__":
    main()
