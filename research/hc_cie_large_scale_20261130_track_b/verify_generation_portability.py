"""Verify unchanged dependencies and replay one pilot in an isolated source tree."""
from __future__ import annotations

from collections import Counter
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from generate import DATA, HERE, _atomic_json, grid, specs
import generation_dependencies as portable
import numpy as np


def tensor_match(previous, current):
    with np.load(previous, allow_pickle=False) as old, np.load(current, allow_pickle=False) as new:
        assert set(old.files) == set(new.files)
        assert all(np.array_equal(old[key], new[key]) for key in old.files)
        return sorted(old.files)


def physical_receipt(receipt):
    return {key: value for key, value in receipt.items() if key not in ("cpu_s", "wall_s")}


def main():
    campaign = HERE.parent.parent / "hc_cie_tap_campaign_20261130"
    sys.path.insert(0, str(campaign))
    import campaign_inputs as original
    import synthetic_forward as original_prep

    symbols = {
        "_bump": original._bump,
        "FFTGreen": original.FFTGreen,
        "_kernel": original._kernel,
        "_atomic_npz": original_prep._atomic_npz,
        "_atomic_json": original_prep._atomic_json,
    }
    for name, function in symbols.items():
        assert inspect.getsource(function).strip() == inspect.getsource(getattr(portable, name)).strip()

    kernel_checks = []
    rng = np.random.default_rng(2026113017)
    conditions = {(spec["electrical"], spec["coarse"], spec["fine"]) for spec in specs()}
    for electrical, coarse, fine in sorted(conditions):
        for side, shift in ((coarse, (0., 0.)), (fine, (1/3, -.25))):
            xy, shape = grid(side, shift), (side, side)
            radius, k = 1 / (side * np.sqrt(np.pi)), 2 * np.pi * electrical
            old = original._kernel(xy, shape, radius, k)
            new = portable._kernel(xy, shape, radius, k)
            assert np.array_equal(old, new)
            a, b = original.FFTGreen(old, shape, Counter()), portable.FFTGreen(new, shape, Counter())
            z = rng.standard_normal((side**2, 2)) + 1j * rng.standard_normal((side**2, 2))
            assert np.array_equal(a.apply(z), b.apply(z))
            assert np.array_equal(a.adjoint(z), b.adjoint(z))
            assert a.cost == b.cost
            kernel_checks.append(dict(electrical=electrical, side=side, shift=list(shift),
                                      kernel_forward_adjoint_exact=True, fft_ledger_exact=True))

    object_id = "B_P02"
    with TemporaryDirectory(dir=HERE, prefix="generation_portability_") as temp:
        local = Path(temp)
        for filename in ("generate.py", "generation_dependencies.py", "inputs.py"):
            shutil.copy2(HERE / filename, local / filename)
        command = [sys.executable, "-B", str(local / "generate.py"), "--part", "pilot",
                   "--ids", object_id, "--workers", "1"]
        result = subprocess.run(command, check=True, capture_output=True, text=True, cwd=local)
        target = local / "data"
        files = [f"online/{object_id}_n05.npz", f"online/{object_id}_n10.npz"]
        files += [f"{role}/{object_id}.npz" for role in ("paired", "truth", "heldout")]
        matches = {path: tensor_match(DATA / path, target / path) for path in files}
        old = json.loads((DATA / "forward" / f"{object_id}.json").read_text())
        new = json.loads((target / "forward" / f"{object_id}.json").read_text())
        for key in ("fine", "coarse_reference"):
            assert physical_receipt(old[key]) == physical_receipt(new[key])
        assert old["relative_grid_gap"] == new["relative_grid_gap"]

    receipt = dict(status="PASS", extracted_verbatim=list(symbols), kernel_checks=kernel_checks,
                   standalone_object_id=object_id, standalone_outputs_equal=matches,
                   standalone_stdout=[json.loads(line) for line in result.stdout.splitlines()],
                   physical_receipts="Exact fine/coarse numerical receipts, with CPU and wall timers excluded",
                   relative_grid_gap_exact=True)
    _atomic_json(HERE / "GENERATION_PORTABILITY.json", receipt)
    print(json.dumps({"status": receipt["status"], "exact_kernel_cases": len(kernel_checks),
                      "standalone_replay": object_id}))


if __name__ == "__main__":
    main()
