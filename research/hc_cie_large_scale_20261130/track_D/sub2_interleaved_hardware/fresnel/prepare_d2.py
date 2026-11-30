"""Prepare observed masks, training-only packs, and separate evaluation data."""

from argparse import ArgumentParser
import csv
import time

from common import HERE, RAW, LAYOUTS, SPLITS, directions, incident_fit, json_write, legacy_la, np, save
from scipy.special import hankel1

EXPECTED_2001 = {
    "dielTM_dec8f": ("F01-offset-cylinder", tuple(range(1, 9))),
    "dielTM_dec4f": ("F01-offset-cylinder", (4, 8, 12, 16)),
    "twodielTM_8f": ("F01-two-cylinders", tuple(range(1, 9))),
    "twodielTM_4f": ("F01-two-cylinders", (4, 8, 12, 16)),
}
FOAM_SOURCES = {"FoamDielInt": 8, "FoamDielExt": 8, "FoamTwinDiel": 18, "FoamMetExt": 18}
CAMPAIGNS = {"2001": "2001_iop_17_6_301", "2005": "2005_iop_21_6_S09"}


def directions_and_geometry(year, name, freq):
    if year == "2001":
        # Predeclared grid by acquisition band, including the 2001 high sweep.
        return 36, 72, .72, .76, 40 if freq <= 8 else 60, .16
    return FOAM_SOURCES[name[:-2]], 360, 1.67, 1.67, 60, .20


def rows_to_fields(rows, ns, nr):
    ids = rows[:, :2].astype(int) - 1
    src, rec = ids.T
    assert np.array_equal(rows[:, :2], ids + 1)
    assert np.all((src >= 0) & (src < ns)) and np.all((rec >= 0) & (rec < nr))
    assert len(set(map(tuple, ids))) == len(ids) and np.isfinite(rows).all()
    target = np.full((nr, ns), np.nan + 1j*np.nan)
    empty = target.copy()
    target[rec, src] = np.conj((rows[:, 3] + 1j*rows[:, 4]) - (rows[:, 5] + 1j*rows[:, 6]))
    empty[rec, src] = np.conj(rows[:, 5] + 1j*rows[:, 6])
    return target, empty


def port_keys(tx_angle, rx_angle, colocated):
    if not colocated:
        return np.arange(len(rx_angle)*len(tx_angle)).reshape(len(rx_angle), len(tx_angle))
    tx = tx_angle[None, :]
    rx = rx_angle[:, None]
    return np.minimum(tx, rx)*360 + np.maximum(tx, rx)


def representatives(mask, keys):
    ids = np.flatnonzero(mask)
    _, first = np.unique(keys.ravel()[ids], return_index=True)
    unique = np.zeros_like(mask)
    unique.flat[ids[first]] = True
    return unique


def balanced_mask(observed, keys, tx_angle, rx_angle, colocated):
    ns = len(tx_angle)
    continuous, interleaved = np.arange(ns//2), np.arange(0, ns, 2)
    train_source_union = np.union1d(continuous, interleaved)
    source_hold = ~np.isin(np.arange(ns), train_source_union)
    receiver_hold = (rx_angle >= 245) & (rx_angle < 305)
    if colocated:
        receiver_hold &= ~np.isin(rx_angle, tx_angle[train_source_union])
        reserved_phys = np.union1d(rx_angle[receiver_hold], tx_angle[source_hold])
    else:
        reserved_phys = rx_angle[receiver_hold]
    receiver_train = ~np.isin(rx_angle, reserved_phys)

    double = observed & source_hold[None, :] & receiver_hold[:, None]
    source_only = observed & source_hold[None, :] & ~receiver_hold[:, None]
    common_train_sources = np.isin(np.arange(ns), np.intersect1d(continuous, interleaved))
    receiver_only = observed & common_train_sources[None, :] & receiver_hold[:, None]
    holds = dict(double=double, source_only=source_only, receiver_only=receiver_only)
    forbidden = np.unique(keys[double | source_only | receiver_only])
    assigned = np.empty(0, dtype=keys.dtype)
    for name, mask in holds.items():
        independent = representatives(mask & ~np.isin(keys, assigned), keys)
        assert independent.any(), name
        holds[name] = independent
        assigned = np.union1d(assigned, keys[independent])

    candidate = observed & receiver_train[:, None] & ~np.isin(keys, forbidden)
    raw_pair = []
    for sources, receiver_select in ((continuous, rx_angle <= 180),
                                     (interleaved, np.arange(len(rx_angle)) % 2 == 0)):
        mask = candidate & receiver_select[:, None] & np.isin(np.arange(ns), sources)[None, :]
        raw_pair.append(representatives(mask, keys))
    cm = np.zeros_like(observed)
    im = np.zeros_like(observed)
    for c, i in zip(continuous, interleaved, strict=True):
        cr = np.flatnonzero(raw_pair[0][:, c])
        ir = np.flatnonzero(raw_pair[1][:, i])
        count = min(len(cr), len(ir))
        assert count >= 5, (c, i, len(cr), len(ir))
        cm[cr[np.rint(np.linspace(0, len(cr)-1, count)).astype(int)], c] = True
        im[ir[np.rint(np.linspace(0, len(ir)-1, count)).astype(int)], i] = True

    for train in (cm, im):
        assert np.all(~train | observed)
        assert len(np.unique(keys[train])) == train.sum()
        assert not np.isin(keys[train], forbidden).any()
        assert not train[:, source_hold].any() and not train[receiver_hold].any()
        if colocated:
            endpoints = np.union1d(tx_angle[train.any(axis=0)], rx_angle[train.any(axis=1)])
            held_endpoints = np.union1d(tx_angle[double.any(axis=0)], rx_angle[double.any(axis=1)])
            assert np.intersect1d(endpoints, held_endpoints).size == 0
    assert np.array_equal(cm[:, continuous].sum(axis=0), im[:, interleaved].sum(axis=0))
    return dict(zip(LAYOUTS, (cm, im), strict=True)), holds, source_hold, receiver_hold


def packed_training(y, e, train, rx_pos):
    sources = np.flatnonzero(train.any(axis=0))
    receivers = np.flatnonzero(train.any(axis=1))
    subsets = [np.flatnonzero(train[receivers, s]) for s in sources]
    shape = (max(map(len, subsets)), len(sources))
    y_compact = np.zeros(shape, complex)
    valid = np.zeros(shape, bool)
    receiver_index = np.full(shape[::-1], -1, int)
    for col, subset in enumerate(subsets):
        y_compact[:len(subset), col] = y[receivers[subset], sources[col]]
        valid[:len(subset), col] = True
        receiver_index[col, :len(subset)] = subset
    return dict(Y=y_compact, E=e[:, sources], valid_mask=valid, rx_ids=receiver_index,
                receiver_pos=rx_pos[receivers], source_ids=sources, receiver_ids=receivers)


def eligibility(year, name, freqs):
    if year == "2001":
        if name in EXPECTED_2001:
            cluster, expected = EXPECTED_2001[name]
            assert freqs == expected
            return cluster, "primary", "specified dielectric configuration"
        detail = {
            "rectTE_8f": "unrequested metallic configuration and out-of-scope TE equation",
            "rectTM_cent": "unrequested centered metallic rectangular cylinder",
            "rectTM_dece": "unrequested offset metallic rectangular cylinder",
            "uTM_shaped": "unrequested U-shaped metallic cylinder",
        }
        return "", "excluded", detail[name]
    cluster = name[:-2]
    assert cluster in FOAM_SOURCES
    assert freqs == tuple(range(2, 19 if cluster == "FoamMetExt" else 11))
    if name.endswith("TE"):
        return cluster, "excluded", "TE requires the vector/gradient transmission model outside the common four-arm scalar TM contract"
    if cluster == "FoamMetExt":
        return cluster, "model_mismatch", "metal plus foam measured TM assessed with bounded real dielectric effective proxy"
    return cluster, "primary", "co-polar TM dielectric configuration"


def pack_case(year, path, freq, rows, cluster, tier, out):
    started_cpu, started_wall = time.process_time(), time.perf_counter()
    ns, nr, rt, rr, side, width = directions_and_geometry(year, path.stem, freq)
    tx_angle = 360*np.arange(ns)//ns
    rx_angle = 360*np.arange(nr)//nr
    y, empty = rows_to_fields(rows, ns, nr)
    observed = np.isfinite(y)
    relative = (rx_angle[:, None] - tx_angle) % 360
    assert np.array_equal(observed, (relative >= 60) & (relative <= 300))
    assert np.array_equal(np.isfinite(empty), observed)
    colocated = rt == rr
    keys = port_keys(tx_angle, rx_angle, colocated)
    layouts, holds, hold_tx, hold_rx = balanced_mask(observed, keys, tx_angle, rx_angle, colocated)
    source_pos = rt*directions(tx_angle)
    receiver_pos = rr*directions(rx_angle)
    k = 2*np.pi*freq*1e9/legacy_la.C0
    centers = legacy_la.grid(side, width)
    e, cal, _ = incident_fit(empty, source_pos, receiver_pos, centers, k)
    assert np.isfinite(e).all()
    opposite = (tx_angle+180) % 360 // (360//nr)
    gains = empty[opposite, np.arange(ns)]/(.25j*hankel1(0, k*(rt+rr)))
    cylindrical = .25j*hankel1(0, k*np.linalg.norm(centers[:, None]-source_pos, axis=2))*gains
    case = f"F{year[-2:]}_{path.stem}_{freq:02d}GHz"
    shared = dict(centers=centers, k=k, side=side, width=width, radius=width/(np.sqrt(np.pi)*side))
    for layout, mask in layouts.items():
        save(out/"online"/f"{case}__{layout}.npz", **shared,
             **packed_training(y, e, mask, receiver_pos))
    score_mask = np.logical_or.reduce(list(holds.values()))
    used_tx = np.flatnonzero(score_mask.any(axis=0))
    used_rx = np.flatnonzero(score_mask.any(axis=1))
    used_mask = np.ix_(used_rx, used_tx)
    split_masks = {name: value[used_mask] for name, value in holds.items()}
    save(out/"evaluation_geometry"/f"{case}.npz", **shared,
         E=e[:, used_tx], E_cylindrical=cylindrical[:, used_tx],
         receiver_pos=receiver_pos[used_rx], source_ids=used_tx, receiver_ids=used_rx,
         **split_masks)
    raw_row_ids = np.full(observed.shape, -1, int)
    raw_tx, raw_rx = rows[:, :2].astype(int).T - 1
    raw_row_ids[raw_rx, raw_tx] = np.arange(len(rows))
    save(out/"held_fields"/f"{case}.npz", Y=np.where(score_mask[used_mask], y[used_mask], 0),
         observed=observed, px=raw_row_ids, keys=keys,
         tx_angles=tx_angle, rx_angles=rx_angle, **layouts, **holds)

    cal_count = [len(r["validation_channels"]) for r in cal]
    empty_relative = [r["validation_relative"] for r in cal]
    empty_cylinder = [r["cylindrical_validation_relative"] for r in cal]
    ret = dict(case=case, year=year, cluster=cluster, tier=tier, frequency_GHz=freq,
               file=path.name, side=side, width=width, suite="LA_FRESNEL",
               source_radius_m=rt, receiver_radius_m=rr, raw_count=len(rows),
               independent_raw=int(np.unique(keys[observed]).size),
               hold_source_ids=(np.flatnonzero(hold_tx)+1).tolist(),
               hold_receiver_ids=(np.flatnonzero(hold_rx)+1).tolist(),
               hold_counts={s: int(holds[s].sum()) for s in SPLITS},
               held_directions={s: dict(sources=int(holds[s].any(axis=0).sum()),
                                        receivers=int(holds[s].any(axis=1).sum())) for s in SPLITS},
               double_endpoint_train_intersection_count=0,
               calibration_points=cal_count, empty_validation_relative=empty_relative,
               empty_cyl_validation_relative=empty_cylinder,
               calibration=cal,
               train_edges_shared=int(np.intersect1d(keys[layouts["continuous"]],
                                                    keys[layouts["interleaved"]]).size),
               geometry={})
    for layout, mask in layouts.items():
        src = mask.any(axis=0)
        rec = mask.any(axis=1)
        pair_rx, pair_tx = np.nonzero(mask)
        q = k*(directions(tx_angle)[pair_tx] + directions(rx_angle)[pair_rx])
        bins = np.unique(np.rint(q/(2*np.pi/width)).astype(int), axis=0)
        ret["geometry"][layout] = dict(count=int(mask.sum()), source_ids=(np.flatnonzero(src)+1).tolist(),
            receiver_ids=(np.flatnonzero(rec)+1).tolist(), incident_proxy=float(np.linalg.norm(e[:, src])**2*(width/side)**2),
            data_norm=float(np.linalg.norm(y[mask])), empty_norm=float(np.linalg.norm(empty[mask])),
            q_roi_bins=int(len(bins)), q_cov_eigs=np.linalg.eigvalsh(np.cov(q.T)).tolist(),
            train_counts_per_source=mask[:, src].sum(axis=0).tolist())
    ret["prepare_cpu"] = time.process_time()-started_cpu
    ret["prepare_wall"] = time.perf_counter()-started_wall
    return ret


def main():
    cli = ArgumentParser()
    cli.add_argument("--out", type=type(HERE), default=HERE)
    args = cli.parse_args()
    out = args.out
    for sub in ("online", "evaluation_geometry", "held_fields"):
        (out/sub).mkdir(parents=True, exist_ok=True)
    cases, census = [], []
    for year, folder in CAMPAIGNS.items():
        for path in sorted((RAW/folder).glob("*.exp")):
            data = np.loadtxt(path)
            assert data.shape[1] == 7 and np.isfinite(data).all()
            freqs = tuple(map(int, np.unique(data[:, 2])))
            cluster, tier, reason = eligibility(year, path.stem, freqs)
            for freq in freqs:
                rows = data[data[:, 2] == freq]
                census.append(dict(year=year, file=path.name, cluster=cluster, tier=tier,
                                   GHz=freq, rows=len(rows), reason=reason))
                if tier != "excluded":
                    meta = pack_case(year, path, freq, rows, cluster, tier, out)
                    cases.append(meta)
                    if len(cases) % 8 == 0:
                        print("prepared", len(cases), meta["case"], flush=True)
    with (out/"CENSUS.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, census[0])
        writer.writeheader()
        writer.writerows(census)
    json_write(out/"CASES_AND_MASKS.json", cases)
    assert len(cases) == 68 and len({c["cluster"] for c in cases}) == 6
    print("eligible", len(cases), "archival conditions", len(census), flush=True)


if __name__ == "__main__":
    main()
