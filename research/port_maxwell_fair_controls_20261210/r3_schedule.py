"""Exact acquisition schedules and persistent job keys for the frozen R3 study."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product


SCOPES = ("series_only", "full_5plus_series")
SWITCH_MS = (0, 5, 20)
BUDGETS = (1, 2, 4, 16)
PORT_COUNTS = (2, 4)
ARMS = ("ab", "resistance68p1", "cap0p5")
TO_PARENT = {"ab": None, "resistance68p1": "resistance", "cap0p5": .5,
             "ab_on_resistance68p1": "resistance", "ab_on_cap0p5": .5}
N_FREQUENCIES = 141
N_ANCHORS = 5


@dataclass(frozen=True)
class Job:
    ports: int
    dut: int
    arm: str
    anchor: Fraction
    series: Fraction

    @property
    def key(self):
        a = f"{self.anchor.numerator}d{self.anchor.denominator}"
        s = f"{self.series.numerator}d{self.series.denominator}"
        return f"{self.ports}p_dut{self.dut}_{self.arm}_a{a}_s{s}"

    @property
    def two_arm(self):
        return self.arm.startswith("ab")


def allocate(scope, switch_ms, budget, ports, arm):
    if scope not in SCOPES or arm not in ARMS:
        raise ValueError("unknown acquisition scope or arm")
    elements = N_FREQUENCIES * ports
    extra = N_ANCHORS if scope == "full_5plus_series" else 0
    dressed = 2 if arm == "ab" else 3
    scanned = dressed + extra
    reference = Fraction(budget)
    charged_ms = (3 + extra) * (switch_ms + elements * reference)
    series = (charged_ms / scanned - switch_ms) / elements
    anchor = series if extra else reference
    series_ms = dressed * (switch_ms + elements * series)
    anchor_ms = N_ANCHORS * (switch_ms + elements * anchor)
    reconstructed = (series_ms + anchor_ms) if extra else series_ms
    if charged_ms != reconstructed:
        raise ArithmeticError("exact acquisitions differ in charged time")
    metadata = {
        "scope": scope, "switch_ms": switch_ms, "triple_budget_multiplier": budget, "ports": ports, "arm": arm,
        "scan_state_count": scanned, "series_state_count": dressed, "anchor_state_count": N_ANCHORS,
        "anchor_dwell_ms": float(anchor), "series_dwell_ms": float(series),
        "charged_total_ms": float(charged_ms), "total_with_anchors_ms": float(series_ms + anchor_ms),
        "series_scan_ms": float(series_ms), "anchor_scan_ms": float(anchor_ms),
        "time_balance_residual_ms": float(reconstructed - charged_ms),
        "series_dwell_exact": str(series), "anchor_dwell_exact": str(anchor),
    }
    return anchor, series, metadata


def conditions():
    for scope, switch_ms, budget, ports, arm in product(SCOPES, SWITCH_MS, BUDGETS, PORT_COUNTS, ARMS):
        anchor, series, metadata = allocate(scope, switch_ms, budget, ports, arm)
        yield metadata, tuple(Job(ports, dut, arm, anchor, series) for dut in (1, 2, 3))


def formal_jobs():
    # Prioritize by budget so partial interruption can still deliver early
    # conditions with all port counts and topology arms.
    unique = {job for _, group in conditions() for job in group}
    return sorted(unique, key=lambda job: (float(job.anchor), float(job.series), job.ports, job.dut, job.arm))


def matched_park_jobs():
    """Controls omit C on its unchanged physical board at the 1x budget, t_sw=0."""
    return [
        (scope, Job(ports, dut, arm, a, s), Job(ports, dut, full_arm, Fraction(1), Fraction(1)))
        for scope, ports, dut, full_arm in product(SCOPES, PORT_COUNTS, (1, 2, 3), ARMS[1:])
        for arm in (f"ab_on_{full_arm}",)
        for a, s, _ in (allocate(scope, 0, 1, ports, "ab"),)
    ]
