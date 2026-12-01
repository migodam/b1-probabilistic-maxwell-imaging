"""Locate the frozen Track A and TAP implementations in a checkout or replay bundle."""
from pathlib import Path
import os
import sys


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parents[1]
TRACK_A = ARTIFACTS / "hc_cie_large_scale_20261130" / "track_A"
TAP = ARTIFACTS / "hc_cie_tap_campaign_20261130"
TRACK_A_SOURCE = HERE / "inherited" / "track_a"
TAP_SOURCE = HERE / "inherited" / "tap"
if not TRACK_A_SOURCE.is_dir():
    TRACK_A_SOURCE = TRACK_A
if not TAP_SOURCE.is_dir():
    TAP_SOURCE = TAP
os.environ.setdefault("INV_SLAM_TAP_SOURCE", str(TAP_SOURCE))
os.environ.setdefault("PART2_TRACK_A_ROOT", str(TRACK_A_SOURCE))
for directory in (TAP_SOURCE, TRACK_A_SOURCE):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
