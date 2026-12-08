"""Read the fixed material candidates and source archives for the engineering replay."""

import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "research/port_maxwell_wideband_blind_20261208"
OUTPUT = ROOT / ".artifacts/paper1_unified_benchmark_20261208/engineering"
TE_CASES = tuple(f"TEWB{i:02d}" for i in (1, 2, 4, 5, 7, 8))
PEC_CASES = tuple(f"pmwb3d_blind_{i:02d}" for i in range(6))
CASES = {"te": TE_CASES, "pec": PEC_CASES}
SIGMA = 2e-4

for module in (SOURCE / "te", SOURCE / "em", SOURCE / "theory"):
    sys.path.insert(0, str(module))


def reserve_workstation():
    """Use the same one-workload memory slot as the source benchmark."""
    from mac_memory_slot import reserve_mac_memory_slot

    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        if os.environ.get(key) != "1":
            raise RuntimeError(f"Set {key}=1 before launching the engineering replay")
    if os.environ.get("PM_MAXWELL_METAL") == "1":
        raise RuntimeError("The timing replay measures the CPU operator")
    reserve_mac_memory_slot("Paper 1 engineering replay")


def clean_impedances(physics, case):
    import numpy as np

    if physics == "te":
        directory = SOURCE / "te/reference"
        bg_path = directory / "n320_f1.00_empty.npz"
        target_path = directory / f"n320_f1.00_{case}.npz"
        with np.load(bg_path, allow_pickle=False) as empty, np.load(target_path, allow_pickle=False) as target:
            zb, zt = empty["te"], target["te"]
        num = len(zb)
        zeros = np.zeros((num, num), complex)
        return zb, zt, (zeros, np.eye(num), zeros), 1., tuple(map(str, (bg_path, target_path)))

    from blind_models import make_array, rf_terms, select_array

    directory = SOURCE / "em/qualified"
    sealed_path = directory / "sealed" / f"{case}.npz"
    legal_path = directory / "legal" / f"{case}.npz"
    with np.load(sealed_path, allow_pickle=False) as source, np.load(legal_path, allow_pickle=False) as legal:
        array = make_array(float(legal["gap"]), float(legal["loss"]), float(legal["reference"]))
        instrument = select_array(array, "T100")
        zb = source["T100_zb"]
        zt = zb + source["T100_dz"]
    terms = rf_terms(instrument, "T100")
    radial_order = np.argsort(np.arctan2(instrument.centers[:, 1], instrument.centers[:, 0]))
    port_order = (2 * radial_order[:, None] + np.arange(2)).ravel()
    indices = np.ix_(port_order, port_order)
    return zb[indices], zt[indices], tuple(item[indices] for item in terms), instrument.reference, (str(sealed_path),)
