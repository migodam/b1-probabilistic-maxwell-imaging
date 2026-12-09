"""Terminate full manufacturer RF-switch networks at one 50-ohm reference plane."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / ".artifacts" / HERE.name / "hardware"

DEVICES = {
    "PE42430": {
        "archive": "https://psemi.com/pdf/zip/PE42430_de_embed_S4P.zip",
        "datasheet": "https://psemi.com/pdf/datasheets/pe42430ds.pdf",
        "band": (1e8, 3e9), "nport": 4, "voltage_token": "25C_3.600V",
    },
    "PE42440": {
        "archive": "https://psemi.com/pdf/zip/112-0290-01_PE42440_S-Parameters.zip",
        "datasheet": "https://psemi.com/pdf/datasheets/pe42440ds.pdf",
        "band": (5e7, 3e9), "nport": 5, "voltage_token": "25C_2.750V",
    },
    "PE42540": {
        "archive": "https://psemi.com/pdf/zip/PE42540.zip",
        "datasheet": "https://psemi.com/pdf/datasheets/pe42540ds.pdf",
        "band": (10., 8e9), "nport": 5, "voltage_token": "25C_3.300V",
    },
}


def read_touchstone(archive, member, nport):
    """Read manufacturer Touchstone 1.x S/RI files with N>=3 row-major ordering."""
    src = archive.read(member).decode("ascii")
    lines = src.splitlines()
    assert all(re.search(rf"Port {k}:\s+{label}\s*$", src, re.M | re.I)
               for k, label in enumerate(("RFC", *(f"RF{i}" for i in range(1, nport))), 1)), member
    header = next(line for line in lines if line.strip().startswith("#")).upper().split()
    if header != ["#", "HZ", "S", "RI", "R", "50"]:
        raise ValueError(f"Unexpected format in {member}: {header}")
    body = " ".join(line.split("!", 1)[0] for line in lines if not line.strip().startswith("#"))
    values = np.fromstring(body, sep=" ").reshape(-1, 1 + 2*nport**2)
    f, entries = values[:, 0], values[:, 1:]
    if np.any(np.diff(f) <= 0) or not np.isfinite(values).all():
        raise ValueError(f"Invalid sweep: {member}")
    return f, (entries[:, ::2] + 1j*entries[:, 1::2]).reshape(-1, nport, nport)


def switch_s(device, archive_path, frequency):
    """Read all selected states and interpolate complex entries in the rated band."""
    spec = DEVICES[device]
    frequency = np.atleast_1d(frequency)
    if not np.all((frequency >= spec["band"][0]) & (frequency <= spec["band"][1])):
        raise ValueError(f"{device} is specified only over {spec['band']}")
    states, source = [], []
    with ZipFile(archive_path) as archive:
        for selected in range(1, spec["nport"]):
            token = f"{spec['voltage_token']}"
            matches = [name for name in archive.namelist()
                       if token in name and re.search(rf"_RF{selected}_S[45]P_", name)]
            if len(matches) != 1:
                raise ValueError(f"Ambiguous or missing {device} RF{selected} data: {matches}")
            f, matrix = read_touchstone(archive, matches[0], spec["nport"])
            if frequency.min() < f.min() or frequency.max() > f.max():
                raise ValueError(f"Extrapolation outside Touchstone sweep in {matches[0]}")
            i = np.clip(np.searchsorted(f, frequency), 1, len(f)-1)
            t = (frequency - f[i-1]) / (f[i] - f[i-1])
            states.append((1-t[:, None, None])*matrix[i-1] + t[:, None, None]*matrix[i])
            source.append({"state": selected, "file": matches[0], "points": len(f),
                           "sample_from_hz": f[0], "sample_to_hz": f[-1]})
    return np.stack(states, axis=1), source


def passive_reciprocal(s):
    """Make a disclosed minimal symmetric/passive correction for numerical replay."""
    sym = .5*(s + s.swapaxes(-2, -1))
    left, singular, right = np.linalg.svd(sym)
    clipped = (left * np.minimum(singular, 1.)[..., None, :]) @ right
    return .5*(clipped + clipped.swapaxes(-2, -1))


def termination_gamma(frequency, nthrow, topology="open_short_match", factors=None):
    """Physical load reflection at the RF pins, with explicit layout assumptions.

    Use standard e^(+i omega t) phasors at this point. The full switch network
    must be combined before transformation to the archived Maxwell convention.
    """
    f = np.asarray(frequency)[..., None]
    w = 2*np.pi*f
    factors = np.ones((nthrow, 3)) if factors is None else np.asarray(factors)
    r, l, c = np.moveaxis(factors, -1, 0)
    open_impedance = 1/(1/(1e5*r[..., 0]) + 1j*w[..., 0]*.15e-12*c[..., 0])
    short_impedance = .10*r[..., 1] + 1j*w[..., 0]*.35e-9*l[..., 1]
    if topology == "reactive":
        match_impedance = .45*r[..., 2] + 1j*(w[..., 0]*.35e-9*l[..., 2]
                                              - 1/(w[..., 0]*.70e-12*c[..., 2]))
    elif topology == "open_short_match":
        match_impedance = 49.9*r[..., 2] + 1j*w[..., 0]*.35e-9*l[..., 2]
    else:
        raise ValueError(topology)
    states = np.stack(np.broadcast_arrays(open_impedance, short_impedance, match_impedance), axis=-1)
    if nthrow == 4:
        parked = np.broadcast_to(49.9*r[..., 3], states.shape[:-1])
        states = np.concatenate((states, parked[..., None]), axis=-1)
    return (states-50)/(states+50)


def close_throws(scattering, loads):
    """RFC reflection including the full coupled OFF-path and ON-path matrices."""
    sb = scattering[..., 1:, 1:]
    coupling = scattering[..., 1:, 0]
    incident = np.linalg.solve(np.eye(sb.shape[-1]) - loads[..., :, None]*sb,
                               (loads*coupling)[..., None])[..., 0]
    return scattering[..., 0, 0] + np.sum(scattering[..., 0, 1:]*incident, axis=-1)


def load_isolated(scattering, loads):
    """Use just the selected measured two-port and physically match the others."""
    zeroed = np.zeros_like(loads)
    selected = np.arange(scattering.shape[-3])
    zeroed[..., selected, selected] = loads[..., selected, selected]
    return close_throws(scattering, zeroed)


def wall_feed(gamma, frequency, loss_db=.30, delay_s=31e-12):
    """One-way matched stub assumptions promote to two-way reflection loss and phase."""
    return gamma * 10**(-loss_db/10) * np.exp(-4j*np.pi*frequency*delay_s)


def terminated_two_port_equivalents(scattering):
    """B of the selected two-port ABCD and the pure-series matched-loss equivalent."""
    k = np.arange(3)
    selected = k+1
    input_reflection = scattering[k, 0, 0]
    output_reflection = scattering[k, selected, selected]
    forward = scattering[k, selected, 0]
    reverse = scattering[k, 0, selected]
    b = 50*((1+input_reflection)*(1+output_reflection)-reverse*forward)/(2*forward)
    r_loss = 100*(1/abs(forward)-1)
    return b, r_loss


def device_states(device, archive_dir, frequency, *, topology="open_short_match",
                  no_off_loading=False, loss_db=.30, delay_s=31e-12, factors=None):
    path = archive_dir / f"{device}.zip"
    s, source = switch_s(device, path, frequency)
    original = s[0]
    fitted = passive_reciprocal(original)
    gamma_load = termination_gamma(frequency, fitted.shape[-1]-1, topology, factors=factors)
    gamma_load = np.broadcast_to(gamma_load[..., None, :],
                                 (*gamma_load.shape[:-1], fitted.shape[0], fitted.shape[-1]-1))
    response = (load_isolated if no_off_loading else close_throws)(fitted, gamma_load)[..., :3]
    raw = close_throws(original, gamma_load)[..., :3]
    # The historical Maxwell code has e^(-i omega t). Its passive capacitance
    # and propagation phase use the opposite sign from the vendor Touchstone.
    return wall_feed(response, frequency, loss_db, delay_s).conj(), {
        "source": source, "archive_sha256": sha256(path.read_bytes()).hexdigest(),
        "raw_s_max_singular": float(np.linalg.svd(original, compute_uv=False).max()),
        "reciprocity_rel": float(np.linalg.norm(original-original.swapaxes(-1, -2))
                                 / np.linalg.norm(original)),
        "passive_reciprocal_correction_rel": float(np.linalg.norm(fitted-original) / np.linalg.norm(original)),
        "raw_rfc_gamma_plus_time": raw,
        "s_raw": original,
    }


def gamma_records(archive_dir):
    records = []
    for device in DEVICES:
        for freq_ghz in (2.4, 2.65, 2.8, 3.0, 3.36, 3.5):
            frequency = freq_ghz*1e9
            if not DEVICES[device]["band"][0] <= frequency <= DEVICES[device]["band"][1]:
                continue
            for topology in ("open_short_match", "reactive"):
                gam, audit = device_states(device, archive_dir, frequency, topology=topology)
                isolated, _ = device_states(device, archive_dir, frequency, topology=topology,
                                             no_off_loading=True)
                intrinsic, _ = device_states(device, archive_dir, frequency, topology=topology,
                                              loss_db=0., delay_s=0.)
                sc = audit.pop("s_raw")
                raw_gamma = audit.pop("raw_rfc_gamma_plus_time")
                load = termination_gamma(frequency, sc.shape[-1]-1, topology)[:3]
                z = 50*(1+load)/(1-load)
                series = {str(ron): wall_feed((z+ron-50)/(z+ron+50), frequency).conj()
                          for ron in (2., 3.5)}
                chosen = np.arange(3)+1
                selected = sc[np.arange(3), chosen, 0]
                off = np.stack([np.delete(sc[k, 1:, 0], k) for k in range(3)])
                series_b, loss_r = terminated_two_port_equivalents(sc)
                out = dict(device=device, frequency_ghz=freq_ghz, topology=topology,
                           ref_ohm=50, gamma=[[float(v.real), float(v.imag)] for v in gam],
                           raw_vendor_reflections_50ohm=[[float(v.real), float(v.imag)] for v in raw_gamma],
                           insertion_db=(-20*np.log10(abs(selected))).tolist(),
                           abcd_b_ohm_plus_time=[[float(v.real), float(v.imag)] for v in series_b],
                           pure_series_matched_loss_eq_ohm=loss_r.tolist(),
                           isolation_db_all_off_throws=(-20*np.log10(abs(off))).tolist(),
                           ideal_same_termination_gamma={
                               ron: [[float(v.real), float(v.imag)] for v in states]
                               for ron, states in series.items()},
                           min_state_distance=min(float(abs(a-b)) for a,b in combinations(gam, 2)),
                           off_loading_max_delta=float(max(abs(gam-isolated))),
                           wall_feed_max_delta=float(max(abs(gam-intrinsic))),
                           max_gamma=float(max(abs(gam))), **audit)
                records.append(out)
    return records


def separation_sweep(archive_dir):
    report = {}
    for device, spec in DEVICES.items():
        upper = min(3.5e9, spec["band"][1])
        frequency = np.arange(2.4e9, upper+1., 1e7)
        data, _ = switch_s(device, archive_dir/f"{device}.zip", frequency)
        loads = termination_gamma(frequency, data.shape[-1]-1)
        reflection = close_throws(passive_reciprocal(data), loads[:, None, :])[:, :3]
        wall = wall_feed(reflection, frequency[:, None])
        distances = [abs(wall[:, i]-wall[:, j]) for i, j in combinations(range(3), 2)]
        minimum = np.min(np.stack(distances), axis=0)
        report[device] = {
            "frequency_hz": frequency.tolist(),
            "min_pair_distance": minimum.tolist(),
            "minimum": float(minimum.min()),
            "fraction_at_or_above_0_65": float(np.mean(minimum >= .65)),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path, default=OUT/"vendor")
    parser.add_argument("--output", type=Path, default=OUT/"switch_networks.json")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(gamma_records(args.vendor), indent=2, allow_nan=False)+"\n")
    sweep = args.output.with_name("switch_sweep.json")
    sweep.write_text(json.dumps(separation_sweep(args.vendor), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
