"""Build the Direction 3 corpus from frozen training and offline source archives."""

import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import numpy as np
from scipy.fft import next_fast_len
from scipy.ndimage import binary_fill_holes
from scipy.special import hankel1, j1

from data import DATA, HERE, path_safe_id, verify_online


ROOT = HERE.parents[2]
ARTIFACTS = ROOT / ".artifacts"
R8 = ROOT / "research/delegated/max_struct_r1/r8_worktree"
PART1 = ARTIFACTS / "va_cie_tap_20261201/part1_current_space"
CARVE = ARTIFACTS / "carve_isp_20261201/track2_cascade_carving_net/evaluation_assets"
SRAP = ROOT / "research/srap_cie_array_study_20261121/data"
HISTORY = ROOT / "research/limited_aperture_routed_dr_20261120"
TOP = ROOT / "research/top_venue_killtest_20261120/.runs/public"
TM = ROOT / "research/tm_information_boundary_20261202"
TM_DATA = ARTIFACTS / TM.name
FRESNEL_RAW = ROOT / "research/delegated/a2_literature/data"
HISTORICAL_EXPOSURE = "prior inversions scored on this material and observation"
PART1_EXPOSURE = "independent in VA-CIE Part 1 and scored before Direction 3"
FRESNEL_EXPOSURE = "historically measured and scored; evaluation ports excluded from this run's fit"
HISTORICAL_CASES = (
    "la180_austria_rot90_eps3p5", "la180_austria_rot180_eps3p5",
    "la180_austria_rot0_eps4p0", "la180_double_rings_eps4p0",
    "la180_eccentric_shell_eps4p5", "la180_coupled_triplet_eps4p5",
    "la180_kinked_bar_eps4p0", "la180_core_shell_eps5p0", "la180_hollow_square_bar_eps4p0",
)
GROUPS = ("part1", "srap", "austria", "history", "tm_bound", "fresnel")


def import_source(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def save(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **values)
    temp.replace(path)


def rel(path):
    return str(path.relative_to(ROOT))


def direction(angles):
    return np.column_stack((np.cos(angles), np.sin(angles)))


def disk_kernel(centers, shape, radius, k):
    grid = centers.reshape(tuple(shape) + (2,))
    iy, ix = np.meshgrid(*(np.arange(1 - side, side) for side in shape), indexing="ij")
    delta = iy[..., None] * (grid[1, 0] - grid[0, 0]) + ix[..., None] * (grid[0, 1] - grid[0, 0])
    diagonal = (iy == 0) & (ix == 0)
    distance = np.linalg.norm(delta, axis=-1)
    kr = k * radius
    entry = 0.5j * np.pi * kr * j1(kr) * hankel1(0, k * np.where(diagonal, 1, distance))
    entry[diagonal] = 0.5j * np.pi * kr * hankel1(1, kr) - 1
    pad = tuple(next_fast_len(2 * side - 1) for side in shape)
    kernel = np.zeros(pad, dtype=complex)
    kernel[iy % pad[0], ix % pad[1]] = entry
    return kernel


def pack_online(B, S, Y, centers, shape, k0, radius, tx_geometry, rx_geometry, tx_kind, *,
                mask=None, kernel0=None, bounds=(0., 20.), delta=None, loss=0.,
                source_ids=None, receiver_ids=None, m_init=None, measured=False):
    mask = np.ones_like(Y, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if kernel0 is None:
        kernel0 = disk_kernel(centers, shape, radius, k0)
    values = dict(B=B, S=S, Y=np.where(mask, Y, 0.), mask=mask, centers=centers,
                  shape=np.asarray(shape), k0=np.asarray(k0), radius=np.asarray(radius), kernel0=kernel0,
                  lower=np.asarray(bounds[0]), upper=np.asarray(bounds[1]),
                  delta=np.asarray(np.nan if delta is None else delta), loss=np.asarray(loss),
                  source_ids=np.arange(Y.shape[1]) if source_ids is None else np.asarray(source_ids),
                  receiver_ids=np.arange(Y.shape[0]) if receiver_ids is None else np.asarray(receiver_ids),
                  m_init=np.zeros(len(centers)) if m_init is None else np.asarray(m_init),
                  tx_geometry=np.asarray(tx_geometry), rx_geometry=np.asarray(rx_geometry),
                  tx_kind=np.asarray(tx_kind), measured=np.asarray(measured))
    verify_online(values)
    return values


def pack_truth(material, shape, *, interior=None, background=None, cavity=None, **held):
    field = np.asarray(material).reshape(shape)
    # Common operational regions from the area-averaged material, unless specified by the original geometric study.
    target = field > 0.1 * field.max()
    interior = target if interior is None else np.asarray(interior).reshape(shape)
    background = ~target if background is None else np.asarray(background).reshape(shape)
    cavity = binary_fill_holes(target) & ~target if cavity is None else np.asarray(cavity).reshape(shape)
    return dict(material=field, interior=interior, background=background, cavity=cavity, **held)


def emit(out, row, public, private):
    oid = path_safe_id(row["observation_id"])
    online = Path("online") / f"{oid}.npz"
    offline = Path("offline") / f"{oid}.npz"
    save(out / online, **public)
    save(out / offline, **private)
    return row | dict(id=oid, online_path=str(online), offline_path=str(offline),
                      fit_ports=int(public["mask"].sum()), measured=bool(public["measured"]),
                      shape=public["shape"].tolist(), tx=public["Y"].shape[1], rx=public["Y"].shape[0],
                      bounds=[float(public["lower"]), float(public["upper"])], loss=float(public["loss"]),
                      delta=float(public["delta"]) if np.isfinite(public["delta"]) else None)


def row_base(group, oid, parent, unit, condition, exposure, source_path, **extra):
    return dict(group=group, observation_id=oid, source_observation_id=parent,
                unit=unit, condition=condition, exposure=exposure, source_path=rel(source_path), **extra)


def prep_part1(out):
    public = PART1 / "inputs/primary"
    manifest = json_read(public / "manifest.json")["observations"]
    rows = []
    for i in range(20):
        unit = f"va1_hold_{i:03}"
        reference_path = PART1 / "sealed/primary" / f"{unit}.npz"
        reference = arrays(reference_path)
        detail = json_read(reference_path.with_suffix(".json"))
        angle = np.deg2rad(detail["design"]["rotation_deg"])
        clean = reference["training_clean"]
        for view in ("half10", "arc12010", "full10", "full20"):
            source_view = "full10" if view == "arc12010" else view
            parent = f"{unit}__{source_view}"
            oid = f"{unit}__{view}"
            source_path = public / "observations" / f"{parent}.npz"
            data = arrays(source_path)
            meta = manifest[parent]
            op = arrays(public / "operators" / f"{meta['operator_id']}.npz")
            shape = tuple(op["shape"])
            aperture = 120 if view == "arc12010" else 180 if view == "half10" else 360
            level = .20 if view == "full20" else .10
            tx, rx = data["source_ids"], data["receiver_ids"]
            y, b, s, delta = data["Y"], data["B"], op["S"], meta["delta"]
            if view == "arc12010":
                # Keep the archive's aperture origin and fixed angular cadence (7 × 14 in 120°).
                tx, rx = tx[:7], rx[:14]
                selection = np.ix_(rx, tx)
                noise = (y - clean)[selection]
                clean_small = clean[selection]
                delta = level * float(np.linalg.norm(clean_small))
                y = clean_small + noise * (delta / np.linalg.norm(noise))
                b, s = b[:, tx], s[rx]
            training_clean = clean[np.ix_(rx, tx)]
            actual_noise = np.linalg.norm(y - training_clean) / np.linalg.norm(training_clean)
            if not np.isclose(actual_noise, level, rtol=1e-12):
                raise ValueError(f"Part 1 noise fraction changed for {oid}")
            fit = pack_online(b, s, y, op["centers"], shape, op["k0"], op["radius"],
                              direction(angle + tx * (2 * np.pi / 20)),
                              1.75 * direction(angle + .031 + rx * (2 * np.pi / 40)),
                              "plane_wave", kernel0=op["kernel0"], bounds=(meta["lower"], meta["upper"]),
                              delta=delta, source_ids=tx, receiver_ids=rx, m_init=data["m_init"])
            truth = pack_truth(reference["material_coarse"], shape,
                               training_clean=training_clean, material_fine=reference["material_fine"],
                               held_b=reference["held_b"], held_s=reference["held_s"], held_y=reference["held_y"],
                               held_tx=direction(reference["held_tx_angles"]),
                               held_rx=1.75 * direction(reference["held_rx_angles"]))
            row = row_base("part1", oid, parent, unit, view, PART1_EXPOSURE, source_path,
                           title_family="va_cie_part1_fresh20", generator="VA-CIE Part 1, generate_cases.py",
                           aperture_deg=aperture, noise_fraction=level, fine_side=meta["metadata"]["fine_side"],
                           held_contract="same-hardware offset-angle noiseless double holdout",
                           derivation=("crop first 7 Tx and 14 Rx; project archived unit noise direction to crop and restore 10% norm"
                                       if view == "arc12010" else "unchanged archived noisy ports"),
                           offline_source=rel(reference_path))
            rows.append(emit(out, row, fit, truth))
    return rows


def array_legacy(path):
    data = arrays(path)
    meta = json.loads(data["case_json"].item())
    shape = (meta["side"],) * 2
    return data, meta, shape


def unseen_points(reference, training):
    return ~np.any(np.linalg.norm(reference[:, None] - training[None, :], axis=2) < 1e-9, axis=1)


def srap_geometry(meta):
    kind = meta["tx_kind"]
    tx = (direction(np.deg2rad(meta["tx_plane_wave_propagation_deg"])) if kind == "plane_wave"
          else np.asarray(meta["tx_line_source_m"]))
    return tx, np.asarray(meta["rx_m"]), kind


def prep_srap(out):
    layouts = ("pw180_10x20", "pw120_10x20", "ls_line_same_10x20", "ls_line_opposite_10x20")
    rows = []
    for i in range(1, 25):
        unit = f"s2d_{i:03}"
        reference_path = SRAP / "public" / f"{unit}__pw360_10x20.npz"
        reference, reference_meta, _ = array_legacy(reference_path)
        ref_tx, ref_rx, _ = srap_geometry(reference_meta)
        for layout in layouts:
            oid = f"{unit}__{layout}"
            source = SRAP / "public" / f"{oid}.npz"
            data, meta, shape = array_legacy(source)
            tx, rx, kind = srap_geometry(meta)
            fit = pack_online(data["E"], data["S"], data["Y"], data["centers"], shape, data["k"],
                              data["radius"], tx, rx, kind, delta=data["delta"])
            truth_path = SRAP / "truth" / f"{oid}.npz"
            with np.load(truth_path, allow_pickle=False) as z:
                material = z["m"]
                family = z["family"].item()
            stx = unseen_points(ref_tx, tx) if kind == "plane_wave" else np.ones(len(ref_tx), dtype=bool)
            srx = unseen_points(ref_rx, rx)
            held = dict(held_b=reference["E"][:, stx], held_s=reference["S"][srx],
                        held_y=reference["Y"][np.ix_(srx, stx)], held_tx=ref_tx[stx], held_rx=ref_rx[srx])
            if not held["held_y"].size:
                raise ValueError(f"No unseen full-ring comparison channels for {oid}")
            truth = pack_truth(material, shape, **held)
            row = row_base("srap", oid, oid, unit, layout, HISTORICAL_EXPOSURE, source,
                           title_family="srap_main24", generator="SRAP data2d.py", fine_side=meta["fine"],
                           specimen_family=family, aperture_deg=meta["nominal_aperture_deg"], noise_fraction=.10,
                           offline_source=rel(truth_path), held_source=rel(reference_path),
                           held_contract=("other frozen array, 10% noisy unseen-coordinate transfer"
                                          if kind == "plane_wave" else
                                          "other frozen array, 10% noisy transfer from line-source fit to plane-wave illumination at unseen receiver coordinates"))
            rows.append(emit(out, row, fit, truth))
    return rows


def history_module():
    sys.path.insert(0, str(R8))
    return import_source("dir3_legacy_la", HISTORY / "run_la_study.py")


def paper_plane_geometry(source_ids, receiver_ids):
    return direction(source_ids * (2 * np.pi / 20)), 3.75 * direction(receiver_ids * (2 * np.pi / 40))


def carve_fit(entry):
    path = CARVE / "online/observations" / f'{entry["id"]}.npz'
    data = arrays(path)
    op = arrays(CARVE / "online/operators" / f'{entry["operator"]}.npz')
    if int(data["mask"].sum()) != entry["fit_ports"]:
        raise ValueError(f"Original port count changed in {path}")
    return path, data, op


def prep_austria(out):
    history = history_module()
    entries = json_read(CARVE / "online/manifest_austria.json")["observations"]
    full = arrays(TOP / "austria_eps4_400MHz.npz")
    full_meta = json.loads(full["case_json"].item())
    rows = []
    for entry in entries:
        oid = entry["id"]
        source, data, op = carve_fit(entry)
        top_source = TOP / f"{oid}.npz"
        native, meta, shape = array_legacy(top_source)
        if not all(np.array_equal(data[a], native[b]) for a, b in (("Y", "Y"), ("B", "E"))):
            raise ValueError(f"The frozen CARVE Austria view changed TOP complex fields: {oid}")
        source_ids, receiver_ids = data["source_ids"], data["receiver_ids"]
        tx, rx = paper_plane_geometry(source_ids, receiver_ids)
        material = history.coarse_truth(meta | {"geom": "austria"}, op["centers"])
        held = {}
        held_contract = "no archived independent held channels for this configuration"
        if "sparse8tx" in oid:
            unused = ~np.isin(full_meta["tx"], source_ids)
            alt_tx, alt_rx = paper_plane_geometry(np.asarray(full_meta["tx"])[unused], np.asarray(full_meta["rx"]))
            held = dict(held_b=full["E"][:, unused], held_s=full["S"], held_y=full["Y"][:, unused],
                        held_tx=alt_tx, held_rx=alt_rx)
            held_contract = "same permittivity/frequency native 20Tx archive, noisy unseen transmitters at all 40 full-ring receivers"
        fit = pack_online(data["B"], op["S"], data["Y"], op["centers"], shape, op["k0"], op["radius"],
                          tx, rx, "plane_wave", mask=data["mask"], kernel0=op["kernel0"],
                          bounds=entry["bounds"], delta=entry["delta"], source_ids=source_ids,
                          receiver_ids=receiver_ids, m_init=data["m_init"])
        unit = f"Austria_eps{meta['eps']:g}".replace(".", "p")
        row = row_base("austria", oid, entry["parent"], unit, oid, HISTORICAL_EXPOSURE, source,
                       title_family="carve2_austria_r02", generator="Zhong et al. template; Inv_SLAM TOP fine TM",
                       frequency_hz=meta["frequency"], eps_r=meta["eps"], fine_side=meta["fine"],
                       aperture_deg=180 if "limited180" in oid else 360, noise_fraction=meta["noise_relative"],
                       statistical_cluster="Austria_template", archived_original=rel(top_source),
                       held_contract=held_contract)
        rows.append(emit(out, row, fit, pack_truth(material, shape, **held)))
    return rows


def prep_history(out):
    history = history_module()
    rows = []
    for oid in HISTORICAL_CASES:
        source = HISTORY / ".runs/public" / f"{oid}.npz"
        data, meta, shape = array_legacy(source)
        ti, ri = np.asarray(meta["tx"]), np.asarray(meta["rx"])
        tx, rx = paper_plane_geometry(ti, ri)
        fit = pack_online(data["E"], data["S"], data["Y"], data["centers"], shape, data["k"], data["radius"],
                          tx, rx, "plane_wave", delta=data["delta"], source_ids=ti, receiver_ids=ri)
        material = history.coarse_truth(meta, data["centers"])
        austria = meta["geom"] == "austria"
        unit = f"Austria_eps{meta['eps']:g}".replace(".", "p") if austria else f"legacy_{meta['geom']}"
        row = row_base("history", oid, oid, unit, "half180", HISTORICAL_EXPOSURE, source,
                       title_family="la_legacy12", generator="11/20 run_la_study.py", aperture_deg=180,
                       frequency_hz=meta["frequency"], eps_r=meta["eps"], orientation_deg=meta["rot_deg"],
                       noise_fraction=meta["noise_relative"], fine_side=meta["fine"],
                       statistical_cluster="Austria_template" if austria else unit,
                       held_contract="no archived independent held channels")
        rows.append(emit(out, row, fit, pack_truth(material, shape)))
    return rows


def prep_tm_bound(out):
    physics = import_source("dir3_tm_bound_physics", TM / "physics.py")
    specimens = import_source("dir3_tm_bound_specimens", TM / "specimens.py")
    parent = "tm01__d2p5__a360__n10"
    source = TM_DATA / "online" / f"{parent}.npz"
    public = arrays(source)
    side = int(public["inverse_side"])
    loss = float(public["loss"])
    aperture = int(public["aperture"])
    parameters = dict(width=float(public["width"]), k=float(public["k"]), rx_radius=float(public["rx_radius"]),
                      loss=loss, quadrature=public["inverse_quadrature"].item(), bounds=tuple(public["bounds"]),
                      receiver_order=4)
    op = physics.TMOperator(side, tx_angles=public["tx_angles"], rx_angles=public["rx_angles"], **parameters)
    with np.load(TM / "astra_vertex_inputs.npz", allow_pickle=False) as certificate:
        active = certificate["active"]
        verified = all(np.array_equal(a, b) for a, b in (
            (op.E, certificate["incident"]), (op.S, certificate["receiver"]),
            (op._green_block(np.arange(op.n), active), certificate["ga"]), (public["Y"], certificate["Y"])))
        if not verified:
            raise ValueError("2.5λ bounded original wave arrays disagree with the interval-certificate input")
        certificate_m = certificate["material"].copy()
    offsets = np.arange(1 - side, side)
    kernel = np.zeros((op.pad, op.pad), dtype=complex)
    kernel[np.ix_(offsets % op.pad, offsets % op.pad)] = op.kernel[np.ix_(abs(offsets), abs(offsets))]
    hold_path = TM_DATA / "heldout/tm01__d2p5.npz"
    hold = arrays(hold_path)
    ref = physics.TMOperator(side, tx_angles=hold["tx_angles"], rx_angles=hold["rx_angles"], **parameters)
    source_held, receiver_held = hold["tx_is_heldout"], hold["rx_is_heldout"]
    train_mask = np.ix_(~receiver_held, ~source_held)
    source_mask = ~receiver_held[:, None] & source_held[None, :]
    receiver_mask = receiver_held[:, None] & ~source_held[None, :]
    joint_mask = receiver_held[:, None] & source_held[None, :]
    raster = specimens.render("tm01", side)
    true = arrays(TM_DATA / "truth/tm01__d2p5.npz")
    private = pack_truth(raster.m, (side, side), interior=raster.strong >= .95,
                         background=raster.background >= .95, cavity=raster.cavity >= .95,
                         material_fine=true["m"].reshape((int(true["side"]),) * 2),
                         training_clean=hold["Y"].T[train_mask],
                         held_b=ref.E[:, source_held], held_s=ref.S[receiver_held], held_y=hold["Y_both"].T,
                         held_tx=direction(hold["tx_held_angles"]), held_rx=op.rx_radius * direction(hold["rx_held_angles"]),
                         B=ref.E, S=ref.S, Y=hold["Y"].T, source_only=source_mask, receiver_only=receiver_mask,
                         double=joint_mask, source_ids=np.arange(len(hold["tx_angles"])),
                         receiver_ids=np.arange(len(hold["rx_angles"])),
                         tx_geometry=direction(hold["tx_angles"]),
                         rx_geometry=op.rx_radius * direction(hold["rx_angles"]), certificate_vertex=certificate_m)
    rows = []
    for oid, fixed_loss in ((parent + "__dir3_lossless", 0.), (parent, loss)):
        fit = pack_online(op.E, op.S, public["Y"].T, op.centers, (side, side), op.k,
                          op.h / np.sqrt(np.pi), direction(op.tx_angles), op.rx_radius * direction(op.rx_angles),
                          "plane_wave", kernel0=kernel, bounds=op.bounds, delta=public["radius"], loss=fixed_loss,
                          source_ids=public["tx_ids"], receiver_ids=public["rx_ids"])
        row = row_base("tm_bound", oid, parent, "tm01", "lossless_model" if fixed_loss == 0 else "certificate_exact",
                       HISTORICAL_EXPOSURE, source, title_family="tm_information_boundary_20261202",
                       generator="deconvolved independent fine TM", aperture_deg=aperture,
                       observed_loss=loss, noise_fraction=float(public["noise"]),
                       held_contract="same-hardware offset-angle noiseless double holdout",
                       offline_source=rel(hold_path), physical_arrays_match_certificate=verified,
                       certificate_scope=("unchanged data and Green; .05i loss removed from inverse material only"
                                          if fixed_loss == 0 else "exact archived finite box certificate contract"))
        rows.append(emit(out, row, fit, private))
    return rows


def measured_description(entry):
    name = entry["parent"].split("__")[0]
    tokens = name.split("_")
    if tokens[0] == "fresnel":
        year = tokens[1]
        frequency = float(tokens[-1].removesuffix("GHz"))
        specimen = "_".join(tokens[2:-1])
    else:
        year, specimen, frequency = "2005", tokens[0], float(tokens[1].removesuffix("GHz"))
    if year == "2001":
        nt, nr, rt, rr = 36, 72, .72, .76
        folder = "2001_iop_17_6_301"
    else:
        nt, nr, rt, rr = (18 if "Twin" in specimen else 8), 360, 1.67, 1.67
        folder = "2005_iop_21_6_S09"
    raw = FRESNEL_RAW / folder / f"{specimen}.exp"
    return year, nt, nr, rt, rr, frequency, raw


def raw_scatter(path, frequency, nt, nr):
    field = np.loadtxt(path, comments="#")
    rows = field[field[:, 2] == frequency]
    source, receiver = rows[:, :2].astype(int).T - 1
    if (not np.array_equal(rows[:, :2], np.column_stack((source, receiver)) + 1)
            or not len(rows) or not np.isfinite(rows).all()
            or not np.all((0 <= source) & (source < nt)) or not np.all((0 <= receiver) & (receiver < nr))
            or len(np.unique(receiver * nt + source)) != len(rows)):
        raise ValueError(f"Malformed registered measured ports {path} at {frequency:g} GHz")
    observed = np.full((nr, nt), np.nan + 1j * np.nan)
    observed[receiver, source] = np.conj((rows[:, 3] + 1j * rows[:, 4]) - (rows[:, 5] + 1j * rows[:, 6]))
    return observed


def reciprocal_edges(nt, nr, co_located):
    if not co_located:
        return np.arange(nr * nt).reshape(nr, nt)
    tx = np.arange(nt)[None, :] * (360 // nt)
    rx = np.arange(nr)[:, None] * (360 // nr)
    return np.minimum(tx, rx) * 360 + np.maximum(tx, rx)


def unique_fit(mask, edges):
    indices = np.flatnonzero(mask)
    _, first = np.unique(edges.flat[indices], return_index=True)
    result = np.zeros_like(mask)
    result.flat[indices[first]] = True
    return result


def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def prep_measured(out):
    entries = json_read(CARVE / "online/manifest_fresnel.json")["observations"]
    scored = CARVE / "sealed_scoring/measured"
    rows = []
    for entry in entries:
        path, fit, op = carve_fit(entry)
        year, nt, nr, rt, rr, freq, raw_path = measured_description(entry)
        tx_id, rx_id = fit["source_ids"], fit["receiver_ids"]
        nc = op["centers"].shape[0]
        tx_xy = rt * direction(np.arange(nt) * (2 * np.pi / nt))
        rx_xy = rr * direction(np.arange(nr) * (2 * np.pi / nr))
        edges = reciprocal_edges(nt, nr, rt == rr)
        native_train = np.zeros((nr, nt), dtype=bool)
        native_train[np.ix_(rx_id, tx_id)] = fit["mask"]
        train = unique_fit(native_train, edges)
        duplicates = int(native_train.sum() - train.sum())
        original = entry["id"].endswith("__dualhold")
        if bool(duplicates) != original:
            raise ValueError(f"Expected internal duplicate reciprocals only for original Fresnel at {path}")
        full_y = np.zeros((nr, nt), dtype=complex)
        training = np.ix_(rx_id, tx_id)
        train_local = train[training]
        full_y[training] = np.where(train_local, fit["Y"], 0.)
        incident = np.zeros((nc, nt), dtype=complex)
        incident[:, tx_id] = fit["B"]
        seen_columns = np.zeros(nt, dtype=bool)
        seen_columns[tx_id] = True
        receivers = None
        held_masks = {}
        held_paths = []
        occupied = np.unique(edges[train])
        for store, output in (("source", "source_only"), ("receiver", "receiver_only"), ("joint", "double")):
            held_path = scored / f"{entry['parent']}__{store}.npz"
            held = arrays(held_path)
            old_tx, old_rx = held["source_ids"], held["receiver_ids"]
            if not np.array_equal(old_rx, np.arange(nr)):
                raise ValueError(f"Unregistered original receive-axis IDs in {held_path}")
            mask = np.zeros((nr, nt), dtype=bool)
            mask[:, old_tx] = held["mask"]
            held_edges = np.unique(edges[mask])
            if (not mask.any() or len(held_edges) != mask.sum() or np.intersect1d(held_edges, occupied).size):
                raise ValueError(f"Strict reciprocal train/held partition is violated by {held_path}")
            occupied = np.union1d(occupied, held_edges)
            if output != "receiver_only" and np.any(train[:, mask.any(axis=0)]):
                raise ValueError(f"Held transmitters reached fitting columns in {held_path}")
            if output != "source_only" and np.any(train[mask.any(axis=1)]):
                raise ValueError(f"Held receivers reached fitting rows in {held_path}")
            if np.any(held["Y"][~held["mask"]] != 0.) or not np.isfinite(held["Y"]).all():
                raise ValueError(f"Scoring file contains values outside its original partition {held_path}")
            held_values = np.zeros_like(full_y)
            held_values[:, old_tx] = held["Y"]
            full_y[mask] = held_values[mask]
            common = seen_columns[old_tx]
            if not np.array_equal(incident[:, old_tx[common]], held["B"][:, common]):
                raise ValueError(f"A source calibration differs between training and scoring for {held_path}")
            incident[:, old_tx] = held["B"]
            seen_columns[old_tx] = True
            if receivers is None:
                receivers = held["S"]
            if not np.array_equal(receivers, held["S"]):
                raise ValueError(f"Receiver matrices differ across scoring families of {held_path}")
            held_masks[output] = mask
            held_paths.append(rel(held_path))
        if not np.array_equal(receivers[rx_id], op["S"]):
            raise ValueError(f"Receiver geometry was misregistered for {path}")
        accepted = train | np.logical_or.reduce(list(held_masks.values()))
        raw = raw_scatter(raw_path, freq, nt, nr)
        error = relative(full_y[accepted], raw[accepted])
        if not np.isfinite(error) or error > 1e-10:
            raise ValueError(f"Complex measured fields do not agree with original {raw_path}, relative deviation {error:g}")
        # Verify ring and receiver numbering independently against the disk-pulse model.
        k, radius = float(op["k0"]), float(op["radius"])
        receiver_check = 0.5j * np.pi * k * radius * j1(k * radius) * hankel1(
            0, k * np.linalg.norm(rx_xy[:, None] - op["centers"][None, :], axis=2))
        axis_error = relative(receivers, receiver_check)
        if axis_error > 1e-10:
            raise ValueError(f"Measured receiver angles are inconsistent with {path}, relative deviation {axis_error:g}")
        if rt == rr:
            deg_tx, deg_rx = np.arange(nt) * (360 // nt), np.arange(nr)
            fit_bearings = np.union1d(deg_tx[train.any(axis=0)], deg_rx[train.any(axis=1)])
            double_physical = (held_masks["double"] & ~np.isin(deg_tx, fit_bearings)[None, :]
                               & ~np.isin(deg_rx, fit_bearings)[:, None])
        else:
            double_physical = held_masks["double"].copy()
        fit_rx = train_local.any(axis=1)
        all_sources = train_local.any(axis=0)
        if not all_sources.all():
            raise ValueError(f"Reciprocity de-duplication removed an original training source {path}")
        fitting_y = np.where(train_local[fit_rx], fit["Y"][fit_rx], 0.)
        delta = entry["delta"]
        if delta is not None:
            delta = entry["metadata"]["noise_ball_relative"] * float(np.linalg.norm(fitting_y))
        fit_values = pack_online(fit["B"], op["S"][fit_rx], fitting_y, op["centers"], tuple(op["shape"]),
                                 k, radius, tx_xy[tx_id], rx_xy[rx_id[fit_rx]], "measured_cylindrical",
                                 mask=train_local[fit_rx], kernel0=op["kernel0"], bounds=entry["bounds"],
                                 delta=delta, source_ids=tx_id, receiver_ids=rx_id[fit_rx], m_init=fit["m_init"], measured=True)
        offline = dict(B=incident, S=receivers, Y=full_y, train_mask=train, **held_masks,
                       joint_physical=double_physical, source_ids=np.arange(nt), receiver_ids=np.arange(nr),
                       tx_geometry=tx_xy, rx_geometry=rx_xy)
        oid = entry["id"] + "__dir3_recip_unique" if original else entry["id"]
        group = "fresnel_2001" if year == "2001" else "fresnel_2005_original" if original else "fresnel_2005_balanced"
        row = row_base("fresnel", oid, entry["id"], entry["unit"], entry["condition"], FRESNEL_EXPOSURE, path,
                       title_family="carve2_fresnel22_r02", measured_group=group, generator="Institut Fresnel / IOP laboratory team",
                       source_doi="10.1088/0266-5611/17/6/301" if year == "2001" else "10.1088/0266-5611/21/6/S09",
                       frequency_hz=freq * 1e9, original_observation_id=entry["parent"], raw_source=rel(raw_path),
                       held_source=held_paths, raw_scatter_relative_error=error, receiver_registration_relative_error=axis_error,
                       repeats_removed=duplicates, fit_ports_before=entry["fit_ports"],
                       held_channels={name: int(mask.sum()) for name, mask in (held_masks | {"joint_physical": double_physical}).items()},
                       reciprocal_groups="unordered pair of colocated metric ports" if rt == rr else
                                         "ordered instrument paths; opposite-role antenna is at a different radius")
        rows.append(emit(out, row, fit_values, offline))
    return rows


PREPARE = dict(zip(GROUPS, (prep_part1, prep_srap, prep_austria, prep_history, prep_tm_bound, prep_measured), strict=True))


def summarize(rows):
    observations = Counter(row["group"] for row in rows)
    units = {g: len({row["unit"] for row in rows if row["group"] == g}) for g in observations}
    statistical = {g: len({row.get("statistical_cluster", row["unit"]) for row in rows if row["group"] == g})
                   for g in observations}
    finite = [row for row in rows if row["group"] in ("part1", "srap", "history")]
    return dict(conditions=dict(observations), distinct_material_or_physical_units=units, statistical_clusters=statistical,
                finite_three_cohorts_material_units=len({r["unit"] for r in finite}),
                finite_three_cohorts_statistical_clusters=len({r.get("statistical_cluster", r["unit"]) for r in finite}),
                measured_subgroups=dict(Counter(row["measured_group"] for row in rows if row["measured"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--group", action="append", choices=GROUPS)
    args = parser.parse_args()
    for group in args.group or GROUPS:
        rows = PREPARE[group](args.out)
        json_write(args.out / f"manifest_{group}.json", rows)
        print(f"{group}: {len(rows)} prepared training records and separate scoring records", flush=True)
    rows = []
    for group in GROUPS:
        path = args.out / f"manifest_{group}.json"
        if path.is_file():
            rows.extend(json_read(path))
    if len({row["observation_id"] for row in rows}) != len(rows):
        raise ValueError("Observation IDs collided across families")
    summary = summarize(rows)
    json_write(args.out / "manifest.json", dict(schema="dir3_training_1", observations=rows, summary=summary))
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
