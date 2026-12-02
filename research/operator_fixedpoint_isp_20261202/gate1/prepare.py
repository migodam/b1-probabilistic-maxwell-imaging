"""Build separate training and scoring folds from frozen Inv_SLAM observations."""
import json
from pathlib import Path
import sys
from time import perf_counter, process_time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in (Path.cwd(), *HERE.parents) if (p / ".artifacts/breakthrough_20261202").is_dir())
ART = ROOT / ".artifacts"
DIR3 = ART / "breakthrough_20261202/dir3_sampling_routed_ap"
HOST = ART / "host_decoupled_weak_target_20261202/single/data"
PART2 = ART / "va_cie_tap_20261201/part2_large_scale_engine"
DATA = HERE / "data"


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def split_view(public, offline, tx, rx, *, noise_radius=None):
    fit = rx[:, None] & tx[None, :]
    y = public["Y"]
    if noise_radius is None:
        noise_radius = float(public["delta"]) * np.sqrt(fit.sum() / y.size)
    private = dict(offline, B=public["B"], S=public["S"], Y=y, train_mask=fit,
                   source_only=rx[:, None] & ~tx[None, :],
                   receiver_only=~rx[:, None] & tx[None, :],
                   double=~rx[:, None] & ~tx[None, :])
    online = dict(public, B=public["B"][:, tx], S=public["S"][rx],
                  Y=y[np.ix_(rx, tx)], mask=np.ones((rx.sum(), tx.sum()), dtype=bool),
                  delta=np.asarray(noise_radius), tx_geometry=public["tx_geometry"][tx],
                  rx_geometry=public["rx_geometry"][rx], source_ids=public["source_ids"][tx],
                  receiver_ids=public["receiver_ids"][rx])
    return online, private


def inherited(origin):
    return (load(DIR3 / "data/online" / (origin + ".npz")),
            load(DIR3 / "data/offline" / (origin + ".npz")))


def host_view(case):
    sys.path.insert(0, str(ROOT / "research/tm_scattering_pathology_20261202"))
    from physics import CoarseTM

    raw = load(HOST / "public" / f"{case}__full.npz")
    truth = load(HOST / "private" / f"{case}.npz")
    tx, rx = truth["source_angles"], truth["receivers_xy"]
    model = CoarseTM(int(raw["n"]), float(raw["width"]), float(raw["k"]), tx, rx)
    shape = (model.n, model.n)
    n_rx, n_tx = raw["Y"].shape
    noise = raw["Y"] - truth["Y_clean"][:n_rx, :n_tx]
    public = dict(B=model.incident, S=model.port, Y=truth["Y_clean"].copy(),
                  centers=model.centers, shape=np.array(shape), k0=raw["k"],
                  radius=np.asarray(model.width / (model.n * np.sqrt(np.pi))),
                  kernel0=np.fft.ifft2(model.Ghat), lower=np.asarray(0.), upper=np.asarray(8.),
                  tx_geometry=np.column_stack((np.cos(tx), np.sin(tx))), rx_geometry=rx,
                  source_ids=np.arange(len(tx)), receiver_ids=np.arange(len(rx)),
                  measured=np.asarray(False), loss=np.asarray(0.), tx_kind=np.asarray("plane_wave"),
                  m_init=np.zeros(model.size))
    public["Y"][:n_rx, :n_tx] = raw["Y"]
    scoring = dict(material=truth["chi_true"].reshape(shape),
                   interior=truth["support_fraction"].reshape(shape) >= .5,
                   background=truth["support_fraction"].reshape(shape) <= .05,
                   cavity=truth["cavity_fraction"].reshape(shape) >= .95,
                   feature_fraction=truth["feature_fraction"], strong_fraction=truth["strong_fraction"],
                   cavity_fraction=truth["cavity_fraction"])
    return split_view(public, scoring, np.arange(len(tx)) < n_tx,
                      np.arange(len(rx)) < n_rx, noise_radius=np.linalg.norm(noise))


def part2_views(case):
    if str(PART2) not in sys.path:
        sys.path.insert(0, str(PART2))
    from multiband_data import load_offline, load_online, track
    from scipy.ndimage import binary_fill_holes

    root = PART2 / "dataset_multiband"
    frequencies = (2, 4, 8)
    side = 128
    scan = load_online(root, case, side, frequencies=frequencies)
    truth = load_offline(root, case, side)
    truth_by_f = {b.electrical: b for b in truth.bands}
    shape = (side, side)
    material = truth.material.reshape(shape)
    weak = material < 0.05 * material.max()
    cavity = binary_fill_holes(~weak) & weak
    settings = json.loads((PART2 / "FROZEN_INVERSE.json").read_text())
    for band in scan.bands:
        f = band.electrical
        info = truth_by_f[f]
        n_rx, n_tx = band.Y.shape
        b_hold = track.source_matrix(scan.centers, f, info.heldout_angles)
        y = np.hstack((info.clean, info.y_holdout_clean))
        y_train = np.hstack((band.Y, np.zeros_like(info.y_holdout_clean)))
        tx_angles = np.r_[band.tx_angles, info.heldout_angles]
        public = dict(B=np.hstack((band.B, b_hold)), S=band.S, Y=y_train,
                      centers=scan.centers, shape=np.array(shape), k0=np.asarray(band.k),
                      radius=np.asarray(scan.radius), kernel0=track.make_kernel(side, f),
                      lower=np.asarray(0.), upper=np.asarray(settings["settings"]["upper"]),
                      roi_mask=np.asarray(scan.roi_mask).ravel(),
                      source_ids=np.r_[band.tx_index, info.heldout_index], receiver_ids=band.rx_index,
                      tx_geometry=np.column_stack((np.cos(tx_angles), np.sin(tx_angles))),
                      rx_geometry=band.rx_xy, measured=np.asarray(False), loss=np.asarray(0.),
                      tx_kind=np.asarray("plane_wave"), m_init=np.zeros(side * side))
        fit_rx = np.arange(n_rx) % 6 != 5
        fit_tx = np.arange(y.shape[1]) < n_tx
        radius = np.linalg.norm((band.Y - info.clean)[fit_rx])
        online, private = split_view(public, dict(material=material, interior=~weak,
                                                   background=weak & ~cavity, cavity=cavity),
                                     fit_tx, fit_rx, noise_radius=radius)
        private["Y"] = y
        yield str(f), online, private


def main():
    wall, cpu = perf_counter(), process_time()
    (DATA / "online").mkdir(parents=True, exist_ok=True)
    (DATA / "offline").mkdir(parents=True, exist_ok=True)
    cases = []

    def write(ident, group, cluster, origins, views, budget):
        for name, online, offline in views:
            if bool(online["measured"]) and not np.isfinite(online["delta"]):
                online["delta"] = np.asarray(0.15 * np.linalg.norm(online["Y"]))
            for kind, arrays in (("online", online), ("offline", offline)):
                np.savez_compressed(DATA / kind / f"{ident}--{name}.npz", **arrays)
        cases.append(dict(id=ident, group=group, cluster=cluster, originals=origins,
                          bands=[v[0] for v in views], wall_cap_s=budget))

    for ident in ("tm01__d2p5__a360__n10", "tm01__d2p5__a360__n10__dir3_lossless"):
        write(ident, "basin", "tm01", ["tm01__d2p5__a360__n10"], [("2p5", *inherited(ident))], 10.)
    for eps in (4, 7):
        origin = f"austria_eps{eps}_400MHz"
        public, offline = inherited(origin)
        nt, nr = public["Y"].shape[1], public["Y"].shape[0]
        for aperture in ("full", "half"):
            if aperture == "full":
                tx, rx = np.arange(nt) % 5 != 4, np.arange(nr) % 5 != 4
            else:
                tx, rx = np.arange(nt) < nt // 2, np.arange(nr) < nr // 2
            view = split_view(public, offline, tx, rx)
            write(f"{origin}__{aperture}_fold", "basin", "Austria", [origin], [("400MHz", *view)], 8.)
    for case in ("strong_weak", "strong_weak_null", "closed_shell", "closed_shell_null"):
        source = case + "__full"
        write(source, "weak", case.replace("_null", ""), [source], [("single", *host_view(case))], 8.)
    for material in ("dielTM_dec8f", "twodielTM_8f"):
        origin = f"fresnel_2001_{material}_2GHz__interleaved"
        write(origin, "fresnel", material, [origin], [("2", *inherited(origin))], 12.)
    for material in ("FoamDielIntTM", "FoamTwinDielTM"):
        origins = [f"fresnel_2005_{material}_{f}GHz__interleaved" for f in (6, 8)]
        views = [(str(f), *inherited(origin)) for f, origin in zip((6, 8), origins, strict=True)]
        for key in ("source_only", "receiver_only", "double"):
            if not np.array_equal(views[0][2][key], views[1][2][key]):
                raise ValueError(f"Unaligned measured fold {key} for {material}")
        write(origins[1], "fresnel", material, [origins[1]], [views[1]], 14.)
        write(f"fresnel_2005_{material}__joint_6_8GHz", "fresnel", material, origins, views, 22.)
    for case in ("part2_main_0020__8l", "part2_main_0024__8l"):
        write(case, "multiring", case, [case], list(part2_views(case)), 100.)
    target = dict(cases=cases, setup_wall_s=perf_counter() - wall, setup_cpu_s=process_time() - cpu)
    (DATA / "manifest.json").write_text(json.dumps(target, ensure_ascii=False, indent=2)+"\n")
    print("Data folds", len(cases), flush=True)


if __name__ == "__main__":
    main()
