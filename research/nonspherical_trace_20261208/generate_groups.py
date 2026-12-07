"""Frozen observation block geometry shared by the new 3D simulation."""

from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = ROOT / "research/maxwell_interface_rank_20261208"
sys.path.insert(0, str(PRIOR))
from trace_gate import K, POSITIONS, SIGMA, polar_modes
from vector_data import port_map

OUT = ROOT / ".artifacts/nonspherical_trace_20261208"
LEGAL_GROUPS = {
    "base": (1., POSITIONS),
    "repeat": (1., POSITIONS),
    "lo": (.82, POSITIONS),
    "hi": (1.30, POSITIONS),
    "ob1": (1., np.array([[.49,.51,.71],[-.66,.55,.51],[.63,.08,-.77],[-.32,-.87,-.37]])),
    "ob2": (1.30, np.array([[.24,-.69,.68],[.82,.56,-.10],[-.81,.34,-.48],[.07,.83,.55]])),
}
DESIGN_GROUPS = {
    "design_port": (1., np.array([[.43,.76,.48],[-.54,.19,-.82]])),
    "design_freq": (1.13, np.array([[.74,.28,.63],[-.40,-.52,.75]])),
}
BLIND = tuple(f"ns_trace26_n{i:02d}" for i in range(1, 8))
ROUND_STRESS_ID = "ns_trace26_n06"
DEV = ("D0", "D1")
