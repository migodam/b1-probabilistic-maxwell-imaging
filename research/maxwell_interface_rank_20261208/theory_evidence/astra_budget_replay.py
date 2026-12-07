"""Recompute each signed contribution using only the archived raw complex waves."""

import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
COMPONENTS = ("bulk", "near", "tensor_trace", "propagation_remainder", "readout")


def replay():
    with np.load(HERE / "astra_volume_budget.npz", allow_pickle=False) as raw:
        mask = raw["held_mask"]
        if mask.shape != (8, 8) or np.count_nonzero(mask) != 15:
            raise ValueError("The original reciprocal 15-channel holdout is required.")
        rows = json.loads((HERE / "astra_volume_budget.json").read_text())["rows"]
        for row in rows:
            prefix = f"e{row['eps_real']:g}_q{row['quad_order']}_d{row['bulk_degree']}_"
            total = raw[prefix + "total"]
            parts = [raw[prefix + name] for name in COMPONENTS]
            closure = np.linalg.norm(np.sum(parts, axis=0)-total)/np.linalg.norm(total)
            target = total[mask]
            shares = [100*np.vdot(target, part[mask]).real / np.vdot(target, target).real for part in parts]
            declared = [row["parts"][name]["signed_percent"] for name in COMPONENTS]
            np.testing.assert_allclose(shares, declared, rtol=1e-12, atol=1e-12)
            if closure > 2e-11:
                raise ArithmeticError("The archived five matrices do not sum to the original raw wave.")
            if row["quad_order"] == 6:
                print(f"{row['eps_real']:g} D{row['bulk_degree']}  " +
                      "  ".join(f"{x:.5f}%" for x in shares) + f"  closure={closure:.3g}")


if __name__ == "__main__":
    replay()
