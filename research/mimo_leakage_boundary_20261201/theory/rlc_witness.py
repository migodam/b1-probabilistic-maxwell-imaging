"""Passive broadband eight-port realization with an exact interior/exterior swap."""
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PORTS = 8
REF = 50.0
L_FEED = 22e-9
L_OSC = 36e-9
MUTUAL = 12e-9
R_FEED = 14.0
R_OSC = 6.5
RESONANCES = (392e6, 590e6)
MODE = np.array([1.0, .9, .67, -.31, .8, -.54, .23, .6])
MODE /= np.linalg.norm(MODE)


def offdiag(a):
    return a - np.diag(np.diag(a))


def branches(frequency, resonances, added_outer_r=0.0):
    """A symmetric RLC impedance. The last branch can be physically detuned."""
    n = PORTS + len(resonances)
    s = -2j * np.pi * frequency
    inductance = np.diag([L_FEED] * PORTS + [L_OSC] * len(resonances))
    inductance[:PORTS, PORTS:] = MUTUAL * MODE[:, None]
    inductance[PORTS:, :PORTS] = inductance[:PORTS, PORTS:].T
    resistances = np.array([R_FEED] * PORTS + [R_OSC] * len(resonances))
    if len(resonances) > 1:
        resistances[-1] += added_outer_r
    elastance = np.zeros(n)
    elastance[PORTS:] = (2 * np.pi * np.asarray(resonances)) ** 2 * L_OSC
    return np.diag(resistances) + s * inductance + np.diag(elastance) / s, inductance


def effective(full):
    m = PORTS
    hidden = full[m:, m:]
    return full[:m, :m] - full[:m, m:] @ np.linalg.solve(hidden, full[m:, :m])


def loaded_current(full, gamma, drive):
    """Independent raw acquisition by a full current solve, including both oscillators."""
    m, n = PORTS, len(full)
    ident = np.eye(m)
    matrix = full.copy()
    matrix[:m] = (ident - gamma) @ full[:m]
    matrix[:m, :m] += REF * (ident + gamma)
    rhs = np.zeros((n, drive.shape[1]), complex)
    rhs[:m] = 2 * np.sqrt(REF) * drive
    current = np.linalg.solve(matrix, rhs)
    voltage = full[:m] @ current
    return (voltage - REF * current[:m]) / (2 * np.sqrt(REF))


def samples():
    # Include a full coupled reciprocal termination, plus matched, diagonal,
    # lossless open and lossless short. Drive and read all eight ports.
    rng = np.random.default_rng(130281)
    unitary = np.linalg.qr(rng.normal(size=(PORTS, PORTS)))[0]
    return [np.zeros((PORTS, PORTS)), np.diag(np.linspace(-.8, .9, PORTS)),
            unitary @ np.diag(np.linspace(-.8, .9, PORTS) * np.exp(
                .4j * np.arange(PORTS))) @ unitary.T, np.eye(PORTS), -np.eye(PORTS)]


def run():
    rows, totals = [], np.zeros((2, 2))
    for freq in (400e6, 460e6):
        pair = [branches(freq, modes)[0] for modes in (RESONANCES, RESONANCES[::-1])]
        baseline = effective(branches(freq, ())[0])
        clean = [effective(branches(freq, (r,))[0]) for r in RESONANCES]
        exposed = [effective(z) for z in pair]
        signal = [np.linalg.norm(offdiag(x - baseline)) for x in clean]
        leakage = [np.linalg.norm(offdiag(x - y)) for x, y in zip(exposed, clean)]
        totals += np.array([signal, leakage]) ** 2
        smat = [loaded_current(z, np.zeros((PORTS, PORTS)), np.eye(PORTS)) for z in pair]
        intervention = [branches(freq, modes, 35.0)[0] for modes in
                        (RESONANCES, RESONANCES[::-1])]
        perturbed = [loaded_current(z, np.zeros((PORTS, PORTS)), np.eye(PORTS))
                     for z in intervention]
        bdiff = [np.linalg.norm(loaded_current(pair[0], g, np.eye(PORTS)) -
                                loaded_current(pair[1], g, np.eye(PORTS))) for g in samples()]
        inferred = REF * (2 * np.linalg.solve(np.eye(PORTS) - smat[0], np.eye(PORTS))
                          - np.eye(PORTS))
        rows.append(dict(frequency_MHz=freq / 1e6, target_norm_ohm=signal,
                         exterior_norm_ohm=leakage, exposed_Z_difference_ohm=float(
                             np.linalg.norm(exposed[0] - exposed[1])),
                         raw_wave_distances_unit_incident_power=bdiff,
                         optional_outer_only_35ohm_intervention_matched_S_distance=float(
                             np.linalg.norm(perturbed[0] - perturbed[1])),
                         min_full_dissipation_ohm=float(np.min(np.linalg.eigvalsh(
                             (pair[0] + pair[0].conj().T) / 2))),
                         physical_S_gain=float(np.linalg.norm(smat[0], 2)),
                         direct_current_to_S_to_Z_error_ohm=float(np.linalg.norm(inferred - exposed[0]))))
    results = dict(port_count=PORTS, s_sign="s = -i omega", unit_mode=MODE.tolist(),
                   feed_R_ohm=R_FEED, oscillator_R_ohm=R_OSC, feed_L_H=L_FEED,
                   oscillator_L_H=L_OSC, mutual_H=MUTUAL,
                   C_F=[1 / ((2 * np.pi * r) ** 2 * L_OSC) for r in RESONANCES],
                   min_L_eigenvalue_H=float(np.linalg.eigvalsh(branches(400e6, RESONANCES)[1])[0]),
                   outcome_names=["inside 392 MHz, exterior 590 MHz", "inside 590 MHz, exterior 392 MHz"],
                   two_band_truth_only_leakage_over_internal=(np.sqrt(totals[1] / totals[0])).tolist(),
                   rows=rows)
    (HERE / "rlc_witness.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results["two_band_truth_only_leakage_over_internal"])
    for row in rows:
        print(row["frequency_MHz"], max(row["raw_wave_distances_unit_incident_power"]),
              row["optional_outer_only_35ohm_intervention_matched_S_distance"])


if __name__ == "__main__":
    run()
