"""Narrow-band first-board nodal twin with the five assembled MEMS packages."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from hardware_switches import HERE, OUT

HISTORY = HERE.parent / "port_maxwell_hardware_bench_20261209"
sys.path.insert(0, str(HISTORY))

from circuit_twin import Circuit, CORNERS, external_loads, feed, resistor_fixture
from simulate import HOLD, SIGMA, STATES, fit_run, loads_at, noise, offline_extrapolation
from simulate import predict_static, summarize_fit, wave


def minimal_board(frequency, state, *, bypass_ff=0., ron_drift=0.):
    """First-board layout assumption and passive C-S comparison coupon.

    The C-S shift is a separately characterized substitution, outside the
    online 5+1 arm. Its copper and series R leave the p and q planes fixed.
    """
    model = Circuit(frequency, 4)
    corner = CORNERS["nominal"]

    def contact(common, end, selected):
        model.ground(end, 1/10e6 + 1j*model.w*corner.pad_ff*1e-15)
        transverse = (corner.ron_ohm*(1+ron_drift) if selected
                      else 1/(1e-9+1j*model.w*corner.coff_ff*1e-15))
        model.edge(common, end, 1/(transverse+2j*model.w*corner.lead_nh*1e-9))

    def park(common, count):
        for _ in range(count):
            end = model.node()
            contact(common, end, False)
            model.ground(end, 1/49.9)

    for p in (0, 1):
        q, shunt = p+2, model.node()
        model.line(p, shunt, 1.65)
        states = (("g", 48.7), ("two_g", 23.2), ("label", (23.2, 348.)[p]))
        for gate, resistance in states:
            end = model.node()
            contact(shunt, end, state == gate or (state == "ring" and gate == "g"))
            model.ground(end, 1/(resistance+.18e-9j*model.w))
        park(shunt, 1)
        model.ground(shunt, 1/10e6+1j*model.w*100e-15)
        if state == "series":
            pad = model.node()
            model.line(p, pad, 2.5)
            model.edge(pad, q, 1/(24.9+.25e-9j*model.w))
        else:
            model.line(p, q, 5.0)
    bridge_ends = []
    for p in (0, 1):
        common, end, branch = model.node(), model.node(), model.node()
        model.line(p, common, 1.85)
        contact(common, end, state == "ring")
        model.line(end, branch, 3.6)
        park(common, 3)
        bridge_ends.append(branch)
    model.edge(*bridge_ends, 1/(97.6+.24e-9j*model.w))
    if bypass_ff:
        model.cap(bridge_ends[0], 3, bypass_ff*1e-15)
    injection, end = model.node(), model.node()
    model.line(0, injection, 1.4)
    contact(injection, end, False)
    model.ground(end, 1/10e6+1j*model.w*.5e-12)
    park(injection, 3)
    return model.reduce(4)


def simulate(frequency):
    base = {state: minimal_board(frequency, state) for state in (*STATES, "series")}
    upstream, stale = feed(frequency, 2, 1), feed(frequency, 2, 0)
    termination = external_loads(frequency, 2)
    load_library = loads_at(base, np.tile(np.eye(2), (len(frequency), 1, 1)))
    rows = []
    for cap, drift in ((0., 0.), (2., 0.), (10., 0.), (0., .002)):
        online = {state: minimal_board(frequency, state, bypass_ff=cap, ron_drift=drift)
                  for state in (*STATES, "series")}
        for d in range(3):
            background = resistor_fixture(frequency, 2, d)
            target = resistor_fixture(frequency, 2, d, target=True)
            seed = 110907+d
            calibrated = fit_run(frequency, base, online, upstream, background, target,
                                 termination, seed, noise_rms=SIGMA)
            closure = offline_extrapolation(frequency, base, online, 2, termination,
                                            upstream, background, target)
            rng = np.random.default_rng(seed)
            for _ in STATES:
                noise(np.zeros_like(target), rng, SIGMA)
            clean = wave(upstream, online["off"], target)
            # Equal total integration idealization with six scans. Using the
            # same complex direction prevents accidental noise advantage.
            measured = noise(clean, rng, SIGMA/np.sqrt(6))
            predicted, fit = predict_static(base, stale, measured, termination, load_library)
            held = np.stack([wave(upstream, online[HOLD[k]], target+y)
                             for k, y in termination.items()])
            uncal = summarize_fit(frequency, predicted, held, clean, fit, target, background)
            rows.append({"dut": f"pmhw09_n2_dut{d+1}", "bypass_ff": cap, "r_on_drift_pct": 100*drift,
                         "native": calibrated, "stale_solt": uncal, "coupon_transfer": closure})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT/"phase_a.json")
    parser.add_argument("--bins", type=int, default=13)
    args = parser.parse_args()
    frequency = np.linspace(2.4e9, 3.5e9, args.bins)
    start = perf_counter()
    with threadpool_limits(limits=1):
        rows = simulate(frequency)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps({"frequency_hz": frequency.tolist(), "rows": rows,
                                       "elapsed_s": perf_counter()-start}, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
