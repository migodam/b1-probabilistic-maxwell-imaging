"""Generate the sealed open-domain P7-v2 sparse panel. Offline use only."""
import argparse
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter, process_time

for var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
sys.dont_write_bytecode = True
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PARENT = HERE.parent / "port_maxwell_highres_3d_benchmark_20261211"
sys.path.insert(0, str(PARENT))
from contract import (FIT_FREQS, FREQUENCIES, ACTIVE, PORT_COUNT, SEED, SNRS,
                      TARGETS, acquisition_times, load_states, coded, held_probe_response,
                      write_json, write_npz)
from physics import SIDE, Fixture
from acquire import parent_grid, thermal

ROOT = Path(os.environ.get("P7V2_RUN", PROJECT / ".artifacts" / HERE.name))
SOURCE = Path(os.environ.get("P7_PARENT", PROJECT / ".artifacts" / PARENT.name))
N, NF = 12, 24
NAMES = tuple(f"sparse_{i:02d}" for i in range(1, 7))
# Volume fraction, principal axis proportions, real contrasts, projected gap.
SPECS = [
    (.0325, [(1.35, 1, .83)], (3.6,), None),
    (.0460, [(1.70, 1, .72)], (4.1,), None),
    (.0620, [(1.16, 1, .87)], (4.4,), None),
    (.0340, [(1.25, 1, .78), (1.10, 1, .96)], (4.0, 3.1), .05),
    (.0420, [(1.65, 1, .80), (1.20, 1, .82)], (3.8, 3.3), .11),
    (.0510, [(1.17, 1, .93), (1.35, 1, .78)], (4.3, 3.5), .18)
]
GEOM_SEED = 71212261


def draw_geometry(i):
    """Sample geometry without a field, instrument, score, or port location."""
    rng = np.random.default_rng(GEOM_SEED + i)
    total, aspect, peaks, gap = SPECS[i]
    m = len(peaks)
    fractions = total*np.array([1.] if m == 1 else [.56, .44])
    axes = np.asarray(aspect)
    radii = axes * np.cbrt(3*fractions*SIDE**3/(4*np.pi*axes.prod(axis=1)))[:, None]
    for attempt in range(1, 100001):
        rotations = Rotation.from_quat(rng.normal(size=(m, 4))).as_matrix()
        # Columns of each rotation matrix are the principal directions.
        shape = rotations*radii[:, None, :]
        extents = np.linalg.norm(shape, axis=-1)
        offsets = np.zeros((m, 3))
        if m == 2:
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            dist = np.linalg.norm(u @ shape, axis=1).sum()+gap
            offsets[:] = np.outer([-.5, .5], dist*u)
        low = (-SIDE/2+.02 + extents - offsets).max(axis=0)
        high = (SIDE/2-.02 - extents - offsets).min(axis=0)
        if np.any(high <= low):
            continue
        mid = rng.uniform(low, high)
        center = mid + offsets
        if np.linalg.norm(mid) < (.24 if m == 1 else .16) or np.min(np.linalg.norm(center, axis=1)) < .19:
            continue
        assert (abs(center)+extents <= SIDE/2-.02+1e-12).all()
        np.testing.assert_allclose(4*np.pi*radii.prod(axis=1)/3/SIDE**3, fractions)
        return dict(centers=center, radii=radii, rotations=rotations, core_values=np.array(peaks),
                    fractions=fractions, geometry_seed=GEOM_SEED+i, attempts=attempt,
                    projected_gap=0. if gap is None else gap)
    raise RuntimeError("No position satisfying the frozen geometry contract")


def grid(n):
    t = (np.arange(n)+.5-n/2)*SIDE/n
    return np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3)


def rho_squared(p, geom):
    return np.asarray([(((p-c) @ a / r)**2).sum(axis=-1)
                       for c, a, r in zip(geom["centers"], geom["rotations"], geom["radii"])])


def phantom(i):
    geom = draw_geometry(i)
    centers = grid(NF)
    core = rho_squared(grid(N), geom) <= .65**2
    if not np.all(core.any(axis=1)):
        raise ArithmeticError("A frozen core has no voxel centers")
    frac = np.zeros((len(core), NF**3))
    offsets = ((np.arange(4)+.5)/4-.5)*(SIDE/NF)
    for shift in np.ndindex(4, 4, 4):
        occupied = rho_squared(centers + offsets[list(shift)], geom) < 1
        if np.any(occupied.sum(axis=0)>1):
            raise ArithmeticError("Overlapping components")
        frac += occupied/64
    x_fine = (geom["core_values"] @ frac).reshape((NF,)*3)
    x_projected = parent_grid(x_fine)
    return dict(**geom, x_fine=x_fine, x_projected=x_projected,
                core_masks=core.reshape((-1, N, N, N)), support_mask=x_projected >= .30,
                support_fine=x_fine >= .30, fraction_fine=frac.reshape((-1, NF, NF, NF)),
                fraction_coarse=np.stack([parent_grid(v.reshape((NF,)*3)) for v in frac]))


def generate(i, codes, out):
    start, cpu = perf_counter(), process_time()
    name = NAMES[i]
    private = phantom(i)
    # Preserve the parent fixture and receiver random streams by session index.
    rng = np.random.default_rng(SEED+200+i)
    tol = rng.uniform(.995, 1.005, (PORT_COUNT-len(ACTIVE), 3, 3))
    clean = {view: [] for view in ("coded", "fixed", "ideal", "h1", "blank_h1")}
    states, audit = [], []
    for f in FREQUENCIES:
        t0 = perf_counter()
        model = Fixture(NF, f, fine=True, held=True, fft_workers=1)
        np.testing.assert_allclose(model.points, grid(NF), atol=1e-15)
        s, _, _, residual = model.evaluate(private["x_fine"].ravel())
        if not (np.isfinite(residual) and residual < 1e-5 and np.isfinite(s).all()):
            raise ArithmeticError((name, f, residual))
        st = s[:PORT_COUNT, :PORT_COUNT]
        gamma = load_states(codes, f, tol)
        y = coded(st, gamma)
        if f in FIT_FREQS:
            clean["coded"].append(y)
            clean["fixed"].append(st[np.ix_(ACTIVE, ACTIVE)])
            clean["ideal"].append(st)
            clean["h1"].append(held_probe_response(s, gamma))
            clean["blank_h1"].append(held_probe_response(model.background_S, gamma))
        else:
            clean["h2"] = y
            clean["blank_h2"] = coded(model.background_S[:PORT_COUNT, :PORT_COUNT], gamma)
        states.append(s)
        audit.append(dict(frequency=f, max_singular_S16=float(np.linalg.svd(st, compute_uv=False)[0]),
                          **model.last_audit, ledger=dict(model.ledger), wall_s=perf_counter()-t0))
        print(f"{name}  {f:.2f} GHz  residual={residual:.3g}  {perf_counter()-t0:.2f} s", flush=True)
        del model
    clean = {k: np.asarray(v) for k, v in clean.items()}
    private.update(tolerance=tol, fine_s=np.asarray(states),
                   h1_blank=clean["blank_h1"], h2_blank=clean["blank_h2"])
    views = ("coded", "fixed", "ideal", "h1", "h2")
    noise = {view: thermal(rng, clean[view].shape, symmetric=view!="h1") for view in views}
    online = {}
    for view in views:
        private[f"{view}_clean"] = clean[view]
        for snr in SNRS:
            times = acquisition_times(snr)
            dest = online if view in times else private
            sigma = times.get(view, times["coded"])["thermal_sigma"]
            dest[f"{view}_{snr}"] = clean[view]+sigma*noise[view]
            dest[f"{view}_sigma_{snr}"] = sigma
    assert online["coded_70"].shape == (4,24,4,4) and private["h1_70"].shape == (4,24,2,4)
    assert private["h2_70"].shape == (24,4,4) and private["fine_s"].shape == (5,18,18)
    write_npz(out/"vault"/f"{name}.npz", **private)
    write_json(out/"vault"/f"{name}_audit.json",
               dict(target=name, parent_session=TARGETS[i], seconds=perf_counter()-start,
                    cpu_s=process_time()-cpu, true_solver=audit))
    write_npz(out/"legal"/f"{name}.npz", **online)
    print(f"{name} saved, {perf_counter()-start:.2f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"sparse_open")
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    out = args.out
    if out.resolve() == args.source.resolve():
        raise ValueError("Output would collide with the parent study")
    for sub in ("legal", "vault"):
        (out/sub).mkdir(parents=True, exist_ok=True)
    design = args.source/"legal"/"design.npz"
    if not (out/"legal"/"design.npz").exists():
        shutil.copyfile(design, out/"legal"/"design.npz")
    with np.load(out/"legal"/"design.npz") as f:
        codes = f["codes"]
        assert int(f["n_truth"])==NF and int(f["n"])==N and codes.shape==(24,12)
        np.testing.assert_array_equal(f["frequency_ghz"], FIT_FREQS)
    for i, name in enumerate(NAMES):
        if (out/"legal"/f"{name}.npz").exists():
            if not all((out/"vault"/(name+suffix)).exists() for suffix in (".npz","_audit.json")):
                raise FileNotFoundError(f"Missing paired private fields for {name}")
            print(f"{name} already complete", flush=True)
            continue
        generate(i, codes, out)


if __name__ == "__main__":
    main()
