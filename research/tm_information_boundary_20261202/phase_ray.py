"""Full-wave scalar-strength paths and air directional reversals."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time, perf_counter

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.linalg import eig, solve

from physics import TMOperator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARTIFACT = ROOT / ".artifacts/tm_information_boundary_20261202"
APERTURES = (360, 180, 90)
NOISES = (1, 10, 25)
SIZES = (1, 2.5, 4, 6)


def tag(size):
    return f"d{float(size)}".replace(".", "p")


def angle_mask(angles, aperture):
    return np.abs(angles) < np.deg2rad(aperture / 2)


def sqnorm(z):
    return np.vdot(z, z).real


def reinner_rows(x, y):
    return np.einsum("ijk,ijk->i", x.conj(), y, optimize=True).real


class StrengthRay:
    """Solve (I - alpha sqrt(m) G sqrt(m) (1+i loss)) exactly on support."""

    def __init__(self, op, m):
        self.op = op
        self.m = np.asarray(m).ravel()
        ix = np.flatnonzero(self.m)
        root = np.sqrt(self.m[ix])
        coupling = op._green_block(ix, ix) * op.loss_factor * root[:, None] * root
        lam, v = eig(coupling, check_finite=False)
        self.eigen_backward = float(np.linalg.norm(coupling @ v - v * lam) /
                                    np.linalg.norm(coupling))
        self.lam = lam
        self.rx = (op.S[:, ix] * root) @ v * op.loss_factor
        self.tx = solve(v, root[:, None] * op.E[ix], check_finite=False)
        self.born = (op.S @ (op.loss_factor * self.m[:, None] * op.E)).T
        self.modal_gain = np.linalg.norm(self.rx) * np.linalg.norm(self.tx) / np.linalg.norm(self.born)

    def evaluate(self, alpha):
        den = 1 - alpha * self.lam
        fields = self.rx @ ((alpha / den)[:, None] * self.tx)
        deriv = self.rx @ ((1 / den**2)[:, None] * self.tx)
        return fields.T, deriv.T


def roots_and_kinds(x, value, derivative):
    """Isolate sign changes of the analytic first derivative between scan nodes."""
    curve = CubicHermiteSpline(x, value, derivative, extrapolate=False)
    dcurve = curve.derivative()
    roots = np.asarray(dcurve.roots(extrapolate=False))
    roots = roots[np.isfinite(roots) & (roots > x[0] + 1e-7) & (roots < x[-1] - 1e-7)]
    minima, maxima = [], []
    for root in np.unique(np.round(roots, 9)):
        left, right = np.sign(dcurve(root - 1e-6)), np.sign(dcurve(root + 1e-6))
        if left < 0 < right:
            minima.append(float(root))
        elif right < 0 < left:
            maxima.append(float(root))
    return minima, maxima


def linear_crossings(x, value, incoming=-1):
    sign = np.sign(value)
    picked = np.flatnonzero((sign[:-1] == incoming) & (sign[1:] == -incoming))
    return [float(x[i] - value[i] * (x[i + 1] - x[i]) / (value[i + 1] - value[i]))
            for i in picked]


def sector_results(size, aperture, f, df, born, y, fine_clean, a, peak):
    n_y = np.linalg.norm(y)
    residual = f - y
    merit = reinner_rows(residual, residual) / (2 * n_y**2)
    merit_d = reinner_rows(df, residual) / n_y**2
    minima, maxima = roots_and_kinds(a, merit, merit_d)
    born_norm = np.linalg.norm(born)
    radiating_norm = np.linalg.norm(f, axis=(1, 2))
    # Compare the direction to each target strength beta. At beta=0 the
    # observation vanishes and the cosine is undefined.
    projected = -np.einsum("ij,bij->b", born.conj(), f, optimize=True).real
    angle = np.divide(projected, born_norm * radiating_norm,
                      out=np.zeros_like(projected), where=radiating_norm > 0)
    crossings = linear_crossings(a, projected)
    returns = linear_crossings(a, projected, incoming=1)
    fine_norm = np.linalg.norm(fine_clean)
    fine_cosine = float(-np.vdot(born, fine_clean).real / (born_norm * fine_norm))
    first = crossings[0] if crossings else None
    first_idx = int(np.searchsorted(a, first)) if crossings else None
    scale = np.pi * size * peak
    row = {
        "aperture": aperture, "ka_chi_peak": scale, "a0_slope": float(merit_d[0]),
        "a0_cosine": float(merit_d[0] * n_y / born_norm),
        "fine_clean_air_cosine": fine_cosine,
        "minima_count": len(minima), "maxima_count": len(maxima),
        "minima_alpha": ";".join(f"{x:.8g}" for x in minima),
        "maxima_alpha": ";".join(f"{x:.8g}" for x in maxima),
        "boundary0_minimum": bool(merit_d[0] > 0),
        "boundary_end_minimum": bool(merit_d[-1] < 0),
        "beta_first_positive": first,
        "beta_first_left": a[first_idx - 1] if first_idx else None,
        "beta_first_right": a[first_idx] if first_idx else None,
        "ka_beta_chi_first_positive": first * scale if first is not None else None,
        "ka_beta_chi_lower": a[first_idx - 1] * scale if first_idx else None,
        "ka_beta_chi_upper": a[first_idx] * scale if first_idx else None,
        "beta_downward_crossings": ";".join(f"{x:.8g}" for x in returns),
        "beta_upward_crossings": ";".join(f"{x:.8g}" for x in crossings),
        "max_target_beta": a[-1],
    }
    return row, merit, merit_d, angle


def compute_ray(job):
    specimen, size, side, steps, folder, artifact = job
    from specimens import render

    artifact, folder = Path(artifact), Path(folder)
    wall, cpu = perf_counter(), process_time()
    prefix = f"{specimen}__{tag(size)}"
    check_file = artifact / "online" / f"{prefix}__a360__n01.npz"
    with np.load(check_file) as record:
        args = [float(record[x]) for x in ("width", "k", "rx_radius", "loss")]
        tx, rx = record["tx_angles"], record["rx_angles"]
        quadrature = str(record["inverse_quadrature"].item())
    width, k, radius, loss = args
    mat = render(specimen, side)
    m = mat["m"] if isinstance(mat, dict) else mat.m
    peak = float(np.max(m))
    end = min(1.5, 3.0 / peak)
    if end < 1:
        raise ValueError("The target is outside the contrast box")
    alpha = np.unique(np.r_[np.linspace(0, end, steps + 1), 1.0])
    op = TMOperator(side, width, k, tx, rx, radius, loss, quadrature=quadrature,
                    receiver_order=4)
    ray = StrengthRay(op, m)
    values = [ray.evaluate(a) for a in alpha]
    f, df = map(np.stack, zip(*values, strict=True))
    controls = []
    for a in (0.02, 0.25, 0.5, 0.75, 1, end):
        calc, deriv = ray.evaluate(a)
        exact = op.state(a * m, need_rx=False)
        controls.append((a, np.linalg.norm(calc-exact.data)/np.linalg.norm(exact.data),
                         float(exact.linear_error)))
        if a < end and a > 1e-4:
            h = 1e-4
            diff = (op.state((a+h)*m, need_rx=False).data -
                    op.state((a-h)*m, need_rx=False).data) / (2*h)
            controls[-1] += (np.linalg.norm(diff-deriv)/np.linalg.norm(deriv),)
        else:
            controls[-1] += (np.nan,)
    controls = np.asarray(controls)
    if controls[:, 1].max() > 1e-7:
        raise ArithmeticError(f"{prefix} eigensolve failed comparison to direct VIE")
    if np.linalg.norm(df[0]-ray.born)/np.linalg.norm(ray.born) > 1e-7:
        raise ArithmeticError(f"{prefix} air derivative failed Born comparison")

    rows = []
    curves = {"alpha": alpha, "control_columns": np.array(
        ["alpha", "rel_spectral_vs_lu", "lu_vie_residual", "rel_fd_vs_derivative"]),
              "controls": controls}
    full_clean = load_clean(prefix, artifact, tx, rx)
    for aperture in APERTURES:
        itx, irx = np.where(angle_mask(tx, aperture))[0], np.where(angle_mask(rx, aperture))[0]
        mask = np.ix_(itx, irx)
        fx, dfx, bx = f[:, itx][:, :, irx], df[:, itx][:, :, irx], ray.born[mask]
        fine = full_clean[mask]
        clean = fx[np.where(alpha == 1)[0][0]]
        targets = {"self_clean": clean, "fine_clean": fine}
        for noise in NOISES:
            with np.load(artifact / "online" / f"{prefix}__a{aperture}__n{noise:02d}.npz") as rec:
                targets[f"n{noise:02d}"] = rec["Y"]
        for target, y in targets.items():
            row, merit, deriv, cosine = sector_results(size, aperture, fx, dfx, bx, y, fine, alpha, peak)
            idx1 = np.where(alpha == 1)[0][0]
            v = f"a{aperture}_{target}"
            curves[v] = np.stack((merit, deriv, cosine))
            rows.append(dict(specimen=specimen, size=size, target=target, ray_side=side,
                             peak=peak, ray_n=len(alpha), ray_step_max=float(np.diff(alpha).max()),
                             full_alpha1_rel_error=float(np.linalg.norm(fx[idx1]-fine) / np.linalg.norm(fine)),
                             spectral_check=float(controls[:, 1].max()),
                             born_check=float(np.linalg.norm(df[0]-ray.born)/np.linalg.norm(ray.born)),
                             eigen_backward=ray.eigen_backward, modal_gain=ray.modal_gain, **row))
    spent = (process_time() - cpu, perf_counter() - wall)
    for row in rows:
        row["case_cpu_s"], row["case_wall_s"] = spent
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{prefix}__n{side}.npz", **curves)
    write_rows(folder / f"{prefix}__n{side}.csv", rows)
    print(prefix, side, f"{spent[0]:.2f} CPU s", flush=True)
    return rows


def load_clean(prefix, artifact, tx, rx):
    for role in ("truth", "heldout"):
        p = artifact / role / f"{prefix}.npz"
        if not p.is_file():
            continue
        with np.load(p) as data:
            for key in ("Y_clean", "clean", "Y_primary", "data"):
                if key in data and all(x >= y for x, y in
                                       zip(data[key].shape, (len(tx), len(rx)), strict=True)):
                    return data[key][:len(tx), :len(rx)].copy()
    raise KeyError(f"{prefix}: clean observation not in offline archives")


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--out", type=Path, default=HERE / "results/phase")
    parser.add_argument("--side", type=int, default=48)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--specimens", default="tm01,tm02,tm03,tm04")
    parser.add_argument("--sizes", default=",".join(map(str, SIZES)))
    opts = parser.parse_args()
    jobs, rows = [], []
    for specimen in opts.specimens.split(","):
        for size in map(float, opts.sizes.split(",")):
            path = opts.out / f"{specimen}__{tag(size)}__n{opts.side}.csv"
            if path.is_file():
                with path.open(newline="") as f:
                    rows.extend(csv.DictReader(f))
                continue
            base = opts.artifact / "online"
            expected = [base / f"{specimen}__{tag(size)}__a{aperture}__n{noise:02d}.npz"
                        for aperture in APERTURES for noise in NOISES]
            if all(p.is_file() for p in expected):
                jobs.append((specimen, size, opts.side, opts.steps, opts.out, opts.artifact))
    with ProcessPoolExecutor(max_workers=opts.jobs) as pool:
        for batch in pool.map(compute_ray, jobs):
            rows.extend(batch)
    rows.sort(key=lambda r: (r["specimen"], float(r["size"]), int(r["aperture"]), r["target"]))
    write_rows(opts.out / f"summary_n{opts.side}.csv", rows)


if __name__ == "__main__":
    main()
