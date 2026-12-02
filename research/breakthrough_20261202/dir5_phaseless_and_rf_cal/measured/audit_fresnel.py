"""Independently re-read Fresnel readings and verify what each solver pack exposes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import hankel1, j1

from prepare_fresnel import HERE, RAW_DIR, SPECIMENS, source_file, save_json


def rebuild_raw(path, frequency, dimensions):
    """Read the original decimal tokens without the preparation parser."""
    total = np.full(dimensions, np.nan + 1j * np.nan)
    empty = total.copy()
    for line in path.read_text("latin-1").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        source, receiver, ghz, tr, ti, br, bi = line.split()
        if float(ghz) == frequency:
            i, j = int(source) - 1, int(receiver) - 1
            assert not np.isfinite(total[i, j])
            total[i, j] = complex(float(tr), float(ti))
            empty[i, j] = complex(float(br), float(bi))
    return total, empty


def location_key(position):
    return tuple(np.round(position, 8))


def all_orbits(sources, receivers, selection):
    return [tuple(sorted((location_key(sources[i]), location_key(receivers[j]))))
            for i, j in zip(*np.nonzero(selection), strict=True)]


def independent_split(sources, receivers, receive_angles, acquired):
    held_source = np.arange(len(sources)) % 4 == 0
    forbidden_rx = {location_key(point) for point in sources[held_source]}
    train_rx = np.array([(angle < 180 and location_key(point) not in forbidden_rx)
                         for angle, point in zip(receive_angles, receivers, strict=True)])
    train = acquired & train_rx[None, :] & ~held_source[:, None]
    reserved = set(all_orbits(sources, receivers, train))
    hold = []
    for candidates in (acquired & held_source[:, None],
                       acquired & (~held_source[:, None]) & (receive_angles >= 180)[None, :]):
        selected = np.zeros_like(acquired)
        for j, i in zip(*np.nonzero(candidates.T), strict=True):
            key = tuple(sorted((location_key(sources[i]), location_key(receivers[j]))))
            if key not in reserved:
                reserved.add(key)
                selected[i, j] = True
        hold.append(selected)
    return train, *hold


def validate_online(data, tag, arm, native, empty, truth, train, archived, expected_receive):
    common = {"k", "n", "side", "incident", "G_sensor", "train", "source_id",
              "receiver_id", "frequency_GHz", "offset", "power"}
    permitted = common | ({"coherent"} if arm == "coherent" else set())
    exposed = {field.removeprefix(tag) for field in data.files if field.startswith(tag)}
    assert exposed == permitted
    assert np.array_equal(data[tag + "train"], train)
    target = native if arm.startswith("total") else truth
    power = np.where(train, np.abs(target)**2, 0)
    assert np.array_equal(data[tag + "power"], power)
    measured_fields = ("power", "offset", "coherent") if arm == "coherent" else ("power", "offset")
    for field in measured_fields:
        assert not np.any(data[tag + field][~train])
    side = archived["side"].item()
    n = archived["n"].item()
    k = archived["k"].item()
    assert float(data[tag + "side"]) == side
    assert int(data[tag + "n"]) == n
    assert float(data[tag + "k"]) == k
    np.testing.assert_allclose(data[tag + "G_sensor"], expected_receive, rtol=3e-14, atol=3e-14)

    if arm.endswith("_blank_coherent"):
        np.testing.assert_array_equal(data[tag + "incident"], archived["incident_r8"])
        offset = np.where(train, empty.conj(), 0) if arm.startswith("total") else 0
        np.testing.assert_array_equal(data[tag + "offset"], np.broadcast_to(offset, train.shape))
        return
    sources, receivers = archived["sources"], archived["receivers"]
    centers = archived["centers"]
    np.testing.assert_array_equal(data[tag + "source_id"], np.arange(1, len(sources) + 1))
    np.testing.assert_array_equal(data[tag + "receiver_id"], np.arange(1, len(receivers) + 1))
    analytic_incident = np.empty((len(centers), len(sources)), complex)
    analytic_offset = np.zeros(train.shape, complex)
    for i, source in enumerate(sources):
        distances = np.linalg.norm(receivers - source, axis=1)
        kdist = k * np.maximum(distances, 1e-12)
        analytic_port = .25j * hankel1(0, kdist)
        relative = (archived["receiver_degrees"] - archived["source_degrees"][i]) % 360
        blank_only = np.flatnonzero((relative >= 150) & (relative <= 210) & np.isfinite(empty[i]))
        keep = blank_only[np.arange(len(blank_only)) % 3 != 0]
        scale = np.median(np.abs(empty[i, keep]) / np.abs(analytic_port[keep]))
        analytic_incident[:, i] = .25j * hankel1(0, k * np.linalg.norm(centers - source, axis=1)) * scale
        use = train[i]
        analytic_offset[i, use] = abs(empty[i, use]) * (analytic_port[use] / abs(analytic_port[use]))
    np.testing.assert_allclose(data[tag + "incident"], analytic_incident, rtol=3e-14, atol=3e-14)
    compare_offset = analytic_offset if arm == "total" else np.zeros_like(analytic_offset)
    np.testing.assert_allclose(data[tag + "offset"], compare_offset, rtol=3e-14, atol=3e-14)
    if arm == "coherent":
        expected = np.where(train, truth * archived["offline_blank_phase_gauge"].conj()[:, None], 0)
        np.testing.assert_array_equal(data[tag + "coherent"], expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--measured", type=Path, default=HERE)
    args = parser.parse_args()
    manifest = json.loads((args.measured / "MANIFEST.json").read_text())
    observations = {}
    split_summary = []
    for specimen in SPECIMENS:
        for frequency in range(2, 9):
            with np.load(args.measured / "offline" / specimen.identifier / f"{frequency:02d}GHz.npz",
                         allow_pickle=False) as stored:
                archived = dict(stored)
            native, blank = rebuild_raw(source_file(specimen, args.raw), frequency,
                                        archived["total_vna"].shape)
            acquired = np.isfinite(native)
            truth = (native - blank).conj()
            np.testing.assert_array_equal(native, archived["total_vna"])
            np.testing.assert_array_equal(blank, archived["empty_vna"])
            np.testing.assert_array_equal(truth, archived["scattered"])
            np.testing.assert_array_equal(acquired, archived["acquired"])
            train, hold_tx, hold_rx = independent_split(archived["sources"], archived["receivers"],
                                                        archived["receiver_degrees"], acquired)
            for key, mask in (("train", train), ("hold_tx", hold_tx), ("hold_rx", hold_rx)):
                np.testing.assert_array_equal(mask, archived[key])
            orbits = [all_orbits(archived["sources"], archived["receivers"], mask)
                      for mask in (train, hold_tx, hold_rx)]
            assert len(set(orbits[1])) == len(orbits[1]) and len(set(orbits[2])) == len(orbits[2])
            train_orbits, tx_orbits, rx_orbits = map(set, orbits)
            assert not (train_orbits & tx_orbits or train_orbits & rx_orbits or tx_orbits & rx_orbits)
            assert not (train.any(axis=0) & hold_rx.any(axis=0)).any()
            assert not (train.any(axis=1) & hold_tx.any(axis=1)).any()
            key = specimen.identifier, frequency
            split_summary.append(dict(object_id=key[0], frequency_GHz=key[1], acquired=int(acquired.sum()),
                                      train=int(train.sum()), hold_tx=int(hold_tx.sum()), hold_rx=int(hold_rx.sum()),
                                      reciprocal_split_intersections=0))
            dx = archived["side"].item() / archived["n"].item()
            k = archived["k"].item()
            point_separation = np.linalg.norm(archived["receivers"][:, None] - archived["centers"][None, :], axis=2)
            cell_radius = dx / np.sqrt(np.pi)
            port_formula = 0.5j * np.pi * k * cell_radius * j1(k * cell_radius) * hankel1(0, k * point_separation)
            observations[key] = native, blank, truth, train, archived, port_formula

    checks = []
    for pack in manifest["packs"]:
        with np.load(args.measured / pack["path"], allow_pickle=False) as loaded:
            assert loaded["obs_id"].item() == pack["obs_id"]
            for i, ghz in enumerate(pack["frequencies_GHz"]):
                validate_online(loaded, f"f{i}_", pack["arm"], *observations[pack["object_id"], ghz])
            checks.append(dict(path=pack["path"], domain=pack["domain"], frequencies=len(pack["frequencies_GHz"])))
    receipt = dict(objects=len(SPECIMENS), frequencies=len(observations), packs=len(checks),
                   acquired_native_rows=sum(r["acquired"] for r in split_summary),
                   strict_no_measured_blank_or_object_phase_in_online_input=True,
                   raw_archive_values_match=True, independent_coordinate_orbits_match=True,
                   strict_operator_and_receiver_reference_independently_rebuilt=True,
                   amplitude_packs_equal_native_magnitudes_on_training_only=True,
                   scope="scattered power derived from archived coherent subtraction offline",
                   split_by_frequency=split_summary, online_checks=checks)
    save_json(args.measured / "INDEPENDENT_INPUT_AUDIT.json", receipt)
    print({key: receipt[key] for key in ("objects", "frequencies", "packs", "acquired_native_rows")})


if __name__ == "__main__":
    main()
