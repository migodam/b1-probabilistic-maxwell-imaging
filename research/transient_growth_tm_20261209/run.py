"""Execute the paired TSOM and CIE-TSOM trajectories with exact saved states."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, svdvals
import torch

from observations import BETA, CASES, GRID, LEVELS, MF, RTOL, SEEDS, STEPS, TRAIN, load, model_for, noise
from update import Geometry, Update, build_geometry

METHODS = {"tsom": None, "cie": BETA}
GEOMETRY_KEYS = ("B", "S", "U", "GU", "SU", "Vd", "GVd", "SVd", "U_d", "sigma_d")


def write_npz(target, **arrays):
    temporary = target.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(target)


def geometry_file(root):
    return root / "observations/dictionary.npz"


def prepare_geometry(root):
    start = time.perf_counter()
    observation = load(root / "observations", "austria_c4")
    model = model_for(observation)
    singular = svdvals(model.port, check_finite=False)
    rank = np.count_nonzero(singular > RTOL * singular[0])
    geometry = build_geometry(model.incident, model.port, model.G, (GRID, GRID), MF, rank)
    basis = geometry.U.numpy()
    coeff_map = cholesky(basis.conj().T @ basis)
    info = dict(receiver_rank=int(rank), receiver_rtol=RTOL, mf=MF,
                fourier_columns=basis.shape[1], current_rank=geometry.apcs_rank,
                coeff_condition=float(np.linalg.cond(coeff_map)),
                G_setup_columns=basis.shape[1] + int(rank),
                S_setup_columns=basis.shape[1] + int(rank),
                setup_s=time.perf_counter() - start)
    write_npz(geometry_file(root), **{k: getattr(geometry, k).numpy() for k in GEOMETRY_KEYS},
              R=coeff_map, singular=singular, info=json.dumps(info))
    print(json.dumps(info), flush=True)


def open_geometry(root):
    with np.load(geometry_file(root), allow_pickle=False) as n:
        info = json.loads(str(n["info"]))
        geo = Geometry((GRID, GRID), info["mf"], info["current_rank"],
                       **{k: torch.from_numpy(n[k]) for k in GEOMETRY_KEYS})
        return geo, n["R"], info, n["singular"]


def dimensions(obs):
    return tuple(np.linalg.norm(x) for x in (obs["x"], obs["j"][:, :16], obs["e"][:, :16], obs["y"][TRAIN]))


def update_for(geometry, case, method, y=None):
    clean = case["y"][TRAIN].copy()
    weights = 1.0 / np.sum(abs(clean)**2, axis=0)
    return Update(geometry, clean if y is None else y, 0., beta=METHODS[method],
                  bounds=(0., 6.), wd=weights)


def arm_dir(root, case, method):
    return root / "runs" / case / method


def name_for(level, seed):
    return "clean" if level == 0 else f"noise{level*100:g}_seed{seed}"


def run_trajectory(geometry, R, obs, method, level, seed, clean=None, damping=1.0, damp_window=None):
    ideal = obs["y"][TRAIN]
    sx, sj, se, sy = dimensions(obs)
    y = ideal if not level else ideal + level * sy * noise(seed, ideal.shape)
    eps = np.linalg.norm(y - ideal) / sy
    start = time.perf_counter()
    op = update_for(geometry, obs, method, y)
    state = op.initial()
    online = time.perf_counter() - start
    rows, xr, ar, gr, pr, trace = [], [], [], [], [], []
    true = obs["x"]
    mask = true > 0
    j_true, e_true = obs["j"][:, :16], obs["e"][:, :16]
    d_anchor = ((geometry.U_d.mH @ torch.as_tensor(y - ideal)) / geometry.sigma_d[:, None]).numpy()
    anchor2 = np.linalg.norm(d_anchor)**2
    clean_norm = np.linalg.norm(y)
    anchor_current, anchor_field, anchor_ports = op._anchor
    for k in range(STEPS + 1):
        if not k:
            current, field = anchor_current, geometry.B + anchor_field
            difference = anchor_ports - op.Y
            info = None
        else:
            start = time.perf_counter()
            use_damping = damping if damp_window and damp_window[0] <= k <= damp_window[1] else 1.0
            state, info = op.step_with_info(state, first=k == 1, damping=use_damping)
            online += time.perf_counter() - start
            current, field, difference = (info[key] for key in ("current", "field", "data_residual"))
        x, a, g, p = (value.detach().numpy() for value in state)
        j, e = current.numpy(), field.numpy()
        xr.append(x.copy())
        ar.append(a.copy())
        if not level:
            gr.append(g.copy())
            pr.append(p.copy())
        loss = np.linalg.norm(j - x[:, None] * e)
        row = dict(k=k, wall_s=online, material_error=np.linalg.norm(x - true) / sx,
                   inside_error=np.linalg.norm(x[mask] - true[mask]) / sx,
                   background_norm=np.linalg.norm(x[~mask]) / sx,
                   current_error=np.linalg.norm(j - j_true) / sj,
                   field_error=np.linalg.norm(e - e_true) / se,
                   data_residual=np.linalg.norm(difference.numpy()) / clean_norm,
                   original_residual=loss / sj, original_rel_j=loss / max(np.linalg.norm(j), 1e-300),
                   x_norm=np.linalg.norm(x) / sx, j_norm=np.linalg.norm(j) / sj,
                   beta=METHODS[method] or 0., G_iter_columns=0)
        if info is not None:
            damped = use_damping != 1.
            row.update(clip_lower=float(info["clip_lower"].double().mean()),
                       clip_upper=float(info["clip_upper"].double().mean()),
                       pr_restarts=int(info["restart"].sum()),
                       pr_zero=int((info["pr_raw"] <= 0).sum()),
                       alpha_median=float(info["alpha"].median()),
                       damped=int(damped),
                       maxwell_before_current=float(info["maxwell_before_current"]) / sj,
                       maxwell_before_material=float(info["maxwell_before_material"]) / sj,
                       readout_min=float(info["readout_energy"].min()),
                       coefficient_change=float(info["coefficient_relative_change_squared"]))
            trace.append(np.stack([info[key].numpy() for key in ("step_length", "pr_raw", "restart")]))
        if clean is not None:
            da = a - clean["A"][k]
            row.update(g_x=np.linalg.norm(x - clean["x"][k]) / sx / eps,
                       g_J=np.sqrt(anchor2 + np.linalg.norm(R @ da)**2) / sj / eps,
                       g_Jd=np.sqrt(anchor2) / sj / eps,
                       g_Ja=np.linalg.norm(R @ da) / sj / eps)
        rows.append(row)
    arrays = dict(x=np.stack(xr), A=np.stack(ar), Y=y, update=np.stack(trace))
    if not level:
        arrays.update(g=np.stack(gr), p=np.stack(pr))
    return arrays, rows, dict(level=level, seed=seed, noise_actual=eps, steps=STEPS,
                             setup_online_and_loop_s=online, stop_reason="fixed_iteration_budget",
                             actual_G_columns=0, native_fourier_dense_actions_per_step=6,
                             reduced_receiver_actions_per_step=3,
                             field_history="J=Vd[(U_d^H Y)/sigma_d]+U A; E=B+GVd[(U_d^H Y)/sigma_d]+GU A")


def run_case(root, case, method, damp=None):
    torch.set_num_threads(1)
    geometry, R, _, _ = open_geometry(root)
    obs = load(root / "observations", case)
    folder = arm_dir(root, case, method)
    folder.mkdir(parents=True, exist_ok=True)
    if damp is not None:
        factor, first, last = damp
        with np.load(folder / "clean.npz") as f:
            clean = dict(f)
        settings = ((0., 0), *((0.01, seed) for seed in SEEDS))
    else:
        clean = None
        settings = ((0., 0), *((level, seed) for level in LEVELS for seed in SEEDS))
    for level, seed in settings:
        name = name_for(level, seed)
        target = folder / ("damp_" + name if damp else name)
        started = time.perf_counter()
        arrays, rows, receipt = run_trajectory(geometry, R, obs, method, level, seed, clean,
                                               factor if damp else 1., (first, last) if damp else None)
        if level == 0:
            clean = arrays
        receipt.update(case=case, method=method, beta=METHODS[method], platform=platform.platform(),
                       torch=torch.__version__, diagnostic_s=time.perf_counter() - started,
                       damping=damp)
        write_npz(target.with_suffix(target.suffix + ".npz"), **arrays)
        target.with_suffix(target.suffix + ".json").write_text(json.dumps(dict(meta=receipt, trace=rows)) + "\n")
        print(case, method, target.name, "update seconds", round(receipt["setup_online_and_loop_s"], 3),
              "final material error", round(rows[-1]["material_error"], 4), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--geometry", action="store_true")
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--damp", nargs=3, type=float, metavar=("FACTOR", "FIRST", "LAST"))
    args = parser.parse_args()
    if args.geometry:
        prepare_geometry(args.folder)
    else:
        run_case(args.folder, args.case, args.method, args.damp)
