"""Verify original phase-space trajectories and reconstructible native snapshots."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from time import perf_counter

import numpy as np

from linear import FullLS, Geometry, adjoint, norm, relative, SOURCE
import baselines
from mechanism import OUT, archived, state_parts
from online import exact_current
from specimens import CASES, VIEWS


def native_trace(view):
    started = perf_counter()
    model, y, _ = archived(view)
    geom = Geometry(model, y)
    baselines.CHECKPOINTS = tuple(range(1, 201))
    original = baselines.run_method(model, y, "cie_hard", steps=200)
    hist = original["checkpoints"]
    path = SOURCE / "runs" / f"{view}__cie_hard.npz"
    with np.load(path) as published:
        error = np.max(abs(original["chi"] - published["chi"]))
    pieces = dict(chi=original["chi"], objective=original["native_objective"],
                  deterministic=original["profile"]["cie_offset"],
                  state_weights=original["profile"]["cie_eta_state"],
                  data_weights=original["profile"]["cie_eta_data"])
    previous = 0
    representation_error = 0.
    online_error = 0.
    exact_roundtrip = 0.
    with np.load(OUT / "online_200" / f"{view}--native.npz") as bridge:
        audited = dict(zip(bridge["iteration"], bridge["joint_current"], strict=True))
        for end, corner, beta in baselines.FOURIER_SCHEDULE:
            q, rank = geom.native(corner)
            basis = q[:, :rank].copy()
            native = baselines._FourierCurrent(model.n, corner, geom.visible, False)
            steps = np.arange(previous + 1, end + 1)
            mat = np.concatenate([hist[step]["J"] - pieces["deterministic"] for step in steps], axis=1)
            coarse = adjoint(basis) @ mat
            representation_error = max(representation_error, relative(basis @ coarse - mat, mat))
            for step in steps:
                if step in audited:
                    online_error = max(online_error, norm(audited[step] - hist[step]["J"]))
            pieces.update({f"basis_{end}": basis, f"coordinates_{end}": coarse.reshape(rank, len(steps), y.shape[1]).transpose(1, 0, 2),
                           f"steps_{end}": steps, f"beta_{end}": beta,
                           f"fourier_rows_{end}": native.rows, f"fourier_columns_{end}": native.columns})
            previous = end
        exact_roundtrip = norm(audited[0] - pieces["deterministic"])
    if error > 2e-12 or representation_error > 1e-9 or online_error > 2e-12 or exact_roundtrip > 2e-12:
        raise ValueError(f"historical replay drift in {view}")
    np.savez_compressed(OUT / "native_trace" / f"{view}.npz", **pieces)
    return view, dict(material_abs=float(error), coarse_representation_rel=float(representation_error),
                      paid_checkpoint_current_abs=float(online_error), offset_abs=float(exact_roundtrip),
                      offline_wall=perf_counter()-started)


def audit():
    cross = []
    conservation = []
    for case in CASES:
        for aperture in VIEWS:
            view = f"{case}__{aperture}"
            model, y, _ = archived(view)
            folder = OUT / "online_200"
            with np.load(folder / f"{view}--feedback8.npz") as result:
                chi, j, y_physical = result["chi"][-1], result["joint_current"][-1], result["physical_y"][-1]
            raw_state = j - chi[:, None] * (model.incident + model.G(j))
            test = model.port @ (j - model.solve(chi, raw_state, transpose=True)) - y
            conservation.append(dict(view=view, residual_identity_rel=relative(test - (y_physical - y), y)))
            if view not in ("austria__half", "closed_shell__full", "weak_dual__full", "open_cavity__half"):
                continue
            geom = Geometry(model, y)
            with np.load(SOURCE / "runs" / f"{view}__cie_hard.npz") as run:
                for step in (10, 50, 200):
                    chi, beta = run[f"cp_{step}_chi_before_material"], run[f"cp_{step}_beta"].item()
                    a, b, mult, w, d = state_parts(model, geom, chi, y, beta)
                    oracle = FullLS((mult*a) @ geom.dark, model.port @ geom.dark, mult*b,
                                    y-model.port@geom.offset, d/w).oracle
                    q = geom.offset + geom.dark @ oracle
                    b = exact_current(model, geom, y, chi, beta, d/w)
                    cross.append(dict(view=view, step=step, current_rel=relative(b-q,q),
                                      bright_lock_abs=norm(adjoint(geom.visible) @ (b-geom.offset))))
    if max(x["current_rel"] for x in cross) > 1e-8 or max(x["residual_identity_rel"] for x in conservation) > 1e-8:
        raise ValueError("original physical equation cross-check failed")
    return cross, conservation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    started = perf_counter()
    (OUT / "native_trace").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        traces = dict(pool.map(native_trace, (f"{case}__{aperture}" for case in CASES for aperture in VIEWS)))
    cross, conservation = audit()
    (OUT / "ARRAY_AUDIT.json").write_text(json.dumps(dict(native_traces=traces, exact_lu_vs_qr=cross,
        physical_identity=conservation, batch_wall=perf_counter()-started), indent=2) + "\n")


if __name__ == "__main__":
    main()
