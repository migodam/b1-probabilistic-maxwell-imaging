"""Cross-check historical SRAP materials, tuned loads and copied CIE source."""
import json
from pathlib import Path

from replay import DATA, REVIEW, ROOT, archive, sha, close, green
import numpy as np
from scipy.linalg import svdvals


def main():
    generation = json.loads((DATA / "audit/generation_receipt.json").read_text())
    public = json.loads((DATA / "public/observations.json").read_text())
    audit_by_id = {row["observation_id"]: row for row in generation["observations"]}
    if len(public) != 136 or len(audit_by_id) != 136:
        raise ValueError("manifest counts changed")
    for row in public:
        private = audit_by_id[row["observation_id"]]
        if any(row[key] != private[key] for key in row):
            raise ValueError(f"public metadata mismatch {row}")
    object_ids = {r["object_id"]: r for r in generation["material_records"]}
    checks = []
    for i in range(5, 17):
        name = f"s2d_{i:03}"
        record = object_ids[name]
        old_file = ROOT.parents[1] / record["archived_truth"]
        old = archive(old_file)
        new = archive(DATA / "truth" / f"{name}.npz")
        if sha(old_file) != record["archived_truth_sha256"]:
            raise ValueError(f"historical material byte identity changed {old_file}")
        close("historical coarse archive", new["chi_coarse"].ravel(), old["m"], atol=3e-14, rtol=0)
        if str(old["family"]) != str(new["family"]):
            raise ValueError(f"material class changed {name}")
        checks.append(dict(object_id=name, archived_sha256=sha(old_file),
                           max_chi_abs_difference=float(np.max(abs(new["chi_coarse"].ravel() - old["m"])))))

    tuning = []
    for r in (16, 24):
        public_obs = archive(DATA / "public" / f"mimo_new_eccentric_shell__r{r}__n03__empty_tuned.npz")
        pos = public_obs["port_positions"]
        go = green(pos, pos, float(public_obs["wavenumber"]))
        stress = archive(DATA / "audit" / f"stress_scan_r{r}.npz")
        values = np.linspace(-.20, .22, 841)
        sigma = np.array([svdvals((v - .035j) * np.eye(r) - go)[-1] for v in values])
        close("tuning scan reactance values", values, stress["reactance_scan"])
        close("tuning scan minimum singular values", sigma, stress["empty_sigma_min"])
        if sigma.argmin() != stress["empty_sigma_min"].argmin():
            raise ValueError("independent stress scan disagreed on minimizer")
        index = int(np.argmin(sigma))
        tuning.append(dict(port_count=r, scan_count=len(sigma), winning_scan_index=index,
                           chosen_reactance=float(values[index]), resulting_empty_sigma=float(sigma[index]),
                           max_scan_sigma_difference=float(np.max(abs(sigma - stress["empty_sigma_min"])))))
    copied = json.loads((ROOT / "vendor/r8/PROVENANCE.json").read_text())
    for path, expected in copied["sha256"].items():
        if sha(ROOT / "vendor/r8" / path) != expected:
            raise ValueError(f"copied CIE baseline differs from recorded bytes: {path}")
    result = dict(SRAP_archived_chi=checks, stress_tuning=tuning, copied_cie_source_hashes_verified=True,
                  recorded_cie_source_provenance=copied)
    (REVIEW / "input_id_audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
