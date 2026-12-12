"""Fresh high-contrast Galerkin collection and replay of the six frozen targets.

Only this generator accesses true switch errors and clean data before scoring.
The reconstruction code uses the four-frequency data in legal/ only.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from pathlib import Path
from time import perf_counter, process_time
import argparse
import json
import shutil
import sys

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = "port_maxwell_highres_3d_benchmark_20261211"
INPUT = ROOT / ".artifacts" / BASE
OUTPUT = ROOT / ".artifacts" / HERE.parent.name / HERE.name
sys.path.insert(0, str(ROOT / "research" / BASE))
from acquire import contrast, parent_grid, thermal
from contract import (ACTIVE, FIT_FREQS, FREQUENCIES, PORT_COUNT, SEED, TARGETS,
                      acquisition_times, coded, held_probe_response, load_states,
                      write_json, write_npz)
from physics import Fixture

PARENTS = ("eccentric_core_shell", "hollow_cube")


def prepare(src, out, n):
    run = out if n == 24 else out / "ref32"
    for view in ("legal", "vault"):
        (run / view).mkdir(exist_ok=True, parents=True)
    original = src if n == 24 else src / "mps_16x32"
    if (original / "legal").exists():
        for name in TARGETS:
            for sub in (f"legal/{name}.npz", f"vault/{name}.npz", f"vault/{name}_audit.json"):
                if not (run / sub).exists():
                    shutil.copy2(original / sub, run / sub)
    if n == 24:
        shutil.copy2(src / "legal/design.npz", run / "legal/design.npz")
    else:
        # Preserve the exact codebook and generate 16^3 empty-scene operators.
        with np.load(src / "legal/design.npz") as conf:
            design = dict(conf)
        design.update(n=16, n_truth=32,
                      background_s=np.array([Fixture(16, f).background_S for f in FIT_FREQS]))
        write_npz(run / "legal/design.npz", **design)
    return run


def fine_material(points, h, parent):
    """Change material before volume averaging to preserve the exact geometry."""
    x = np.zeros(len(points))
    grid = (np.arange(4) + 0.5) / 4 - 0.5
    for ijk in np.ndindex(4, 4, 4):
        old = contrast(points + h * grid[list(ijk)], parent)
        if parent == "eccentric_core_shell":
            x += np.where(old == 4.4, 8., np.where(old == 1.5, 5., 0.))
        elif parent == "hollow_cube":
            x += np.where(old > 0., 8., 0.)
        else:
            raise KeyError(parent)
    return x / 64.


class CheckedFixture(Fixture):
    """Use the original solver, retaining a larger-restart fallback for hard RHS."""
    def _solve_batch(self, chi, rhs, initial, apply):
        try:
            return super()._solve_batch(chi, rhs, initial, apply)
        except ArithmeticError as exc:
            self.ledger["failed_parent_batches"] += 1
            print("Expanding Krylov space after", str(exc), flush=True)
        diag = 1 - self.self_term * chi
        shape = (1,) + rhs.shape[1:]
        size = rhs[0].size
        def op(v):
            a = v.reshape(shape)
            return (a - apply(chi * a)).ravel()
        A = LinearOperator((size, size), matvec=op, dtype=np.complex128)
        M = LinearOperator((size, size), matvec=lambda v: (v.reshape(shape) / diag).ravel(),
                           dtype=np.complex128)
        fields = np.empty_like(rhs)
        errors = []
        for i, b in enumerate(rhs):
            z, info = gmres(A, b.ravel().astype(np.complex128), M=M, restart=150,
                            maxiter=18, rtol=3e-7, atol=0)
            fields[i] = z.reshape(b.shape)
            err = np.linalg.norm(op(fields[i]) - b.ravel()) / np.linalg.norm(b)
            errors.append(err)
            self.ledger["extended_gmres_rhs"] += 1
            if not np.isfinite(err) or err > 3e-6:
                raise ArithmeticError(f"failed extended VIE audit {info=} {err=}")
        return fields, np.array(errors)


def solve_one(run, n, parent, freq):
    name = parent + "_high"
    item = run / "checkpoints" / f"{name}_{freq:.2f}.npz"
    if item.exists():
        with np.load(item) as a:
            return a["x"], a["s"], a["blank"], json.loads(str(a["receipt"]))
    started, cpu = perf_counter(), process_time()
    model = CheckedFixture(n, freq, fine=True, held=True, fft_workers=1)
    x = fine_material(model.points, model.h, parent).reshape(model.shape)
    s, _, cache, residual = model.evaluate(x.ravel())
    if not np.isfinite(residual) or residual > 1e-5:
        raise ArithmeticError((name, freq, residual))
    receipt = {"frequency": freq, "n_truth": n, "max_singular_S16":
               float(np.linalg.svd(s[:16, :16], compute_uv=False)[0]), **model.last_audit,
               "ledger": dict(model.ledger), "wall_s": perf_counter()-started,
               "cpu_s":process_time()-cpu}
    write_npz(item, x=x, s=s, blank=model.background_S, receipt=json.dumps(receipt))
    print(n, name, freq, "residual", residual, "wall_s", receipt["wall_s"],
          "MVP", model.ledger["green_apply_rhs"], flush=True)
    return x, s, model.background_S, receipt


def generate(run, n, parent):
    name = parent + "_high"
    with np.load(run / "legal/design.npz") as data:
        codes = data["codes"]
        assert int(data["n_truth"]) == n
    # Match each parent's switch and thermal realizations across contrast and grid.
    rng = np.random.default_rng(SEED + 200 + TARGETS.index(parent))
    tolerance = rng.uniform(.995, 1.005, (PORT_COUNT - len(ACTIVE), 3, 3))
    data = {k: [] for k in ("coded","fixed","ideal","h1","blank_h1")}
    audit, waves = [], []
    for f in FREQUENCIES:
        x, s, blank, rec = solve_one(run, n, parent, f)
        audit.append(rec)
        waves.append(s)
        gamma = load_states(codes, f, tolerance)
        pure = s[:16, :16]
        if f in FIT_FREQS:
            data["coded"].append(coded(pure, gamma))
            data["fixed"].append(pure[np.ix_(ACTIVE, ACTIVE)])
            data["ideal"].append(pure)
            data["h1"].append(held_probe_response(s, gamma))
            data["blank_h1"].append(held_probe_response(blank, gamma))
        else:
            data.update(h2=coded(pure, gamma), blank_h2=coded(blank[:16, :16], gamma))
    data = {k: np.asarray(v) for k,v in data.items()}
    private = {"x_fine": x, "x_projected": parent_grid(x), "tolerance": tolerance,
               "fine_s": np.array(waves),"h1_blank":data["blank_h1"],"h2_blank":data["blank_h2"]}
    online = {}
    noise = acquisition_times(70)
    for view in ("coded", "fixed", "ideal", "h1", "h2"):
        clean = data[view]
        private[view+"_clean"] = clean
        eta = thermal(rng, clean.shape, symmetric=(view != "h1"))
        sigma = noise[view if view in noise else "coded"]["thermal_sigma"]
        dest = online if view in noise else private
        dest[view+"_70"] = clean + sigma * eta
        dest[view+"_sigma_70"] = sigma
    write_npz(run / "vault" / f"{name}.npz", **private)
    write_json(run / "vault" / f"{name}_audit.json", {
        "target":name, "parent":parent, "seconds":sum(row["wall_s"] for row in audit),
        "cpu_s":sum(row["cpu_s"] for row in audit), "true_solver":audit})
    write_npz(run / "legal" / f"{name}.npz", **online)
    print("Ready", n, name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=INPUT)
    parser.add_argument("--dest", type=Path, default=OUTPUT)
    parser.add_argument("--n", nargs="+", type=int, choices=[24,32], default=[24,32])
    parser.add_argument("--parents", nargs="+", choices=PARENTS, default=PARENTS)
    args = parser.parse_args()
    for n in args.n:
        run = prepare(args.source, args.dest, n)
        for parent in args.parents:
            generate(run, n, parent)
