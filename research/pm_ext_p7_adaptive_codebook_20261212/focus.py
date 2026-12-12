"""Replay actual CL-APM decisions at the legal 12^3 design states.

Only K=24, T=48 legal files are read. Re-evaluation and all illustrations are
offline diagnostics. No fresh measurements, truth labels or withheld waves are
used. The material design state and the observed prefix are held fixed between
the two choices in a round. Source fields are combined via physical currents.
"""
import argparse
import csv
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

HERE = Path(__file__).resolve().parent
RUN = Path(os.environ.get("P7_RUN", HERE.parents[1] / ".artifacts" / HERE.name))
os.environ.setdefault("MPLCONFIGDIR", str(RUN / "focus" / "mpl"))
sys.path.insert(0, str(HERE.parent / "port_maxwell_highres_3d_benchmark_20261211"))
import numpy as np
from scipy.fft import idctn
from contract import ACTIVE, ACTIVE_UPPER, FIT_FREQS, TARGETS, UPPER, coded, load_states
from network import load_transfer
from physics import Fixture
from reconstruct import regularizer

N = 12
M = N**3
PFX = (8, 12, 16, 20)
EXAMPLES = ("hollow_cube", "eccentric_core_shell", "four_cubes")
NAMES = dict(zip(TARGETS, ["Four Cubes", "Eccentric Core–Shell", "Hollow Cube",
                           "Two Cubes", "Crossed Bars", "Graded Shell"]))


def basis():
    w = np.zeros((64, N, N, N))
    w[(np.arange(64), *np.unravel_index(np.arange(64), (4, 4, 4)))] = 1
    U = idctn(w, axes=(1, 2, 3), norm="ortho").reshape(64, -1).T.copy()
    d = regularizer(N) @ U
    return U, d.T @ d


def rel(a, b):
    return float(np.linalg.norm(a-b) / np.linalg.norm(b))


def project(model, x, codes, U):
    """Compute upper-triangle Jacobian for prefix and both possible batches.

    Only the last eight codes require loaded field maps. Check the material
    tangent from the current-weighted fields against the reciprocal network
    identity, also checking the power-wave current convention independently.
    """
    s, ds, c, resid = model.evaluate(x, jac=True)
    gamma = load_states(codes, model.freq)
    _, B = coded(s, gamma, derivative=True)
    J = (B @ (ds[UPPER] @ U)).reshape(len(codes), 10, 64)
    L = load_transfer(s, ACTIVE, gamma[-8:])
    current = (np.eye(16)-s) @ L
    z = c["impedance"]
    err_I = rel((np.eye(16) + z) @ current, 2*L)
    Eoc = c["fields"].reshape(16, -1).astype(np.complex128)
    E = (current.swapaxes(-1, -2) @ Eoc).reshape(8, 4, 3, M)
    i, j = ACTIVE_UPPER
    gram = np.einsum("kicv,kicv->kiv", E[:, i], E[:, j])
    Jfield = (.5 * model.port_factor * model.alpha) * (gram @ U)
    err_J = rel(Jfield, J[-8:])
    if max(err_I, err_J, resid) > 1e-5 or not np.isfinite([err_I, err_J, resid]).all():
        raise ArithmeticError(f"Loaded-field audit failed: {err_I=} {err_J=} {resid=}")
    # Average power over the four sequential unit drives and the four codes.
    intensity = (abs(E)**2).sum(axis=2).reshape(2, 4, 4, M).mean(axis=(1, 2))
    return J, intensity, np.array([resid, err_I, err_J])


def top_quartile(v):
    out = np.zeros(M, bool)
    out[np.argsort(-v.ravel(), kind="stable")[:M//4]] = True
    return out


def measure(models, U, P, x, obs, cl, static, sigma, before=None, after=None):
    start, cpu = perf_counter(), process_time()
    codes = np.vstack([obs, cl, static])
    projs = [project(m, x.ravel(), codes, U) for m in models]
    raw, energy, audit = (np.stack(a) for a in zip(*projs))
    J = raw.transpose(1, 0, 2, 3).reshape(len(codes), -1, 64) / sigma
    grams = J.real.swapaxes(1, 2) @ J.real + J.imag.swapaxes(1, 2) @ J.imag
    Q0 = P + grams[:-8].sum(axis=0)
    Q = np.stack([Q0, Q0 + grams[-8:-4].sum(axis=0), Q0 + grams[-4:].sum(axis=0)])
    C = np.linalg.inv(Q)
    variance = np.einsum("vip,ip->vi", U @ C, U)
    delta = variance[0] - variance[1:]
    if np.min(variance) <= 0 or np.min(delta) < -1e-12:
        raise ArithmeticError("Invalid pointwise variance reduction")
    d = 2*np.log(np.linalg.cholesky(Q).diagonal(axis1=-2, axis2=-1)).sum(axis=1)
    power = energy.mean(axis=0)
    share = power / power.sum(axis=1, keepdims=True)
    box = np.zeros((N, N, N), dtype=bool)
    box[3:9, 3:9, 3:9] = True
    gradient = np.linalg.norm(np.gradient(x.reshape(N, N, N)), axis=0)
    masks = dict(center=box.ravel(), edge=top_quartile(gradient), uncertain=top_quartile(variance[0]))
    pre_err = rel(C[0], before) if before is not None else 0.
    post_err = rel(C[1], after) if after is not None else 0.
    if not (max(pre_err, post_err) <= 2e-4):
        raise ArithmeticError(f"Posterior mismatch: {pre_err=} {post_err=}")
    row = dict(zip(["max_vie_resid", "max_current_err", "max_dS_field_err"], audit.max(axis=0)))
    row.update(sigma=sigma, cov_pre_err=pre_err, cov_post_err=post_err,
               static_overlap_prefix=len(set(map(tuple, static)) & set(map(tuple, obs))),
               static_overlap_cl=len(set(map(tuple, static)) & set(map(tuple, cl))),
               gain_logdet_cl=d[1]-d[0], gain_logdet_static=d[2]-d[0],
               global_var_drop_cl=delta[0].sum()/variance[0].sum(),
               global_var_drop_static=delta[1].sum()/variance[0].sum(),
               mean_intensity_cl=power[0].mean(), mean_intensity_static=power[1].mean(),
               redistribution_tv=.5*abs(share[0]-share[1]).sum())
    for name, mask in masks.items():
        e = share[:, mask].sum(axis=1)
        r = delta[:, mask].sum(axis=1)/variance[0, mask].sum()
        for j, arm in enumerate(("cl", "static")):
            row[f"{name}_share_{arm}"] = e[j]
            row[f"{name}_var_drop_{arm}"] = r[j]
        row[f"{name}_share_diff_pp"] = (e[0]-e[1])*100
        row[f"{name}_var_drop_diff_pp"] = (r[0]-r[1])*100
        row[f"{name}_joint"] = int((e[0]-e[1] > 1e-10) and (r[0]-r[1] > 1e-10))
    weights = 1 + 3*masks["edge"].astype(float)
    row.update(gain_roi_cl=weights@delta[0], gain_roi_static=weights@delta[1])
    row.update(diagnostic_wall_s=perf_counter()-start, diagnostic_cpu_s=process_time()-cpu)
    maps = dict(estimate=x, intensity_cl=power[0], intensity_static=power[1],
                variance_before=variance[0], variance_cl=variance[1], variance_static=variance[2],
                **{f"mask_{k}": v for k, v in masks.items()})
    return row, {k: v.reshape((N,)*3) for k, v in maps.items()}, C


def read_panel(folder, target, snr, arm):
    def load(arm, names):
        path = folder / f"{target}_{snr}_{arm}_k24_t48.npz"
        with np.load(path, allow_pickle=False) as f:
            return [f[k] for k in names]
    cl, sigma, xs, before, after, gains, delay, timeout = load(
        arm, ("codes", "sigma", "x_history", "post_before", "post_after", "gains", "round_s", "timeout"))
    static, sig_b = load("empty_pad", ("codes", "sigma"))
    if not (len(cl) == len(static) == 24 and np.isclose(sigma, sig_b, rtol=1e-10, atol=1e-15)
            and np.array_equal(cl[:8], static[:8]) and len(xs) == 4):
        raise ValueError(f"Unpaired field comparison in {target} {snr}")
    return cl, static, float(sigma), xs, before, after, gains.sum(axis=1), delay, bool(timeout)


def run(legal, out):
    evidence = out / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    U, P = basis()
    models = [Fixture(N, f) for f in FIT_FREQS]
    rows, maps = [], []
    for snr in (70, 80):
        for target in TARGETS:
            for arm in ("cl", "roi"):
                cl, st, sigma, xs, before, after, gains, delay, timeout = read_panel(legal, target, snr, arm)
                for r, k in enumerate(PFX):
                    data, fields, _ = measure(models, U, P, xs[r], cl[:k], cl[k:k+4], st[k:k+4],
                                              sigma, before[r], after[r])
                    key = "gain_logdet_cl" if arm == "cl" else "gain_roi_cl"
                    gain_err = abs((data[key]-gains[r])/gains[r])
                    if not np.isfinite(gain_err) or gain_err > 2e-4:
                        raise ArithmeticError(f"Acquisition gain mismatch: {gain_err=}")
                    rows.append(dict(target=target, arm=arm, snr=snr, k=24, budget_s=48, prefix=k,
                                     static_arm="empty_pad", round_s=delay[r], timeout=timeout,
                                     gain_recorded=gains[r], gain_replay_err=gain_err, **data))
                    maps.append(dict(target=target, arm=arm, snr=snr, prefix=k, **fields))
                print(target, snr, arm, "four states replayed", flush=True)
    with (evidence / "focus_rounds.csv").open("w", newline="") as file:
        wr = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    for arm in ("cl", "roi"):
        group = [row for row in rows if row["arm"] == arm]
        print(arm, "joint center / edge / uncertainty",
              [sum(r[f"{m}_joint"] for r in group) for m in ("center", "edge", "uncertain")],
              "of", len(group), "rounds, median intensity TV",
              np.median([r["redistribution_tv"] for r in group]),
              "max replayed gain error", max(r["gain_replay_err"] for r in group))
    np.savez_compressed(evidence / "focus_maps.npz",
                        **{k: np.stack([a[k] for a in maps]) for k in maps[0]})


def audit_maps(maps, rows):
    """Reintegrate saved 3-D diagnostics in a different order before plotting."""
    if len(rows) != 2*len(TARGETS)*2*len(PFX):
        raise ValueError("The paired field panel is incomplete")
    for i, r in enumerate(rows):
        if any(str(maps[f][i]) != r[f] for f in ("target", "arm", "snr", "prefix")):
            raise ValueError("CSV and NPZ field labels disagree")
        for region in ("center", "edge", "uncertain"):
            m = maps[f"mask_{region}"][i]
            for arm in ("cl", "static"):
                intensity = maps[f"intensity_{arm}"][i]
                share = intensity[m].sum()/intensity.sum()
                drop = 1-maps[f"variance_{arm}"][i][m].sum()/maps["variance_before"][i][m].sum()
                for name, value in (("share", share), ("var_drop", drop)):
                    if not abs(value-float(r[f"{region}_{name}_{arm}"])) < 1e-12:
                        raise ArithmeticError(f"Inconsistent {region} {name} for {arm}, row {i}")


def render(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator
    ink, slate = "#132b40", "#40596f"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": ink,
                         "xtick.color": slate, "ytick.color": slate, "axes.edgecolor": "#a7b8c4",
                         "axes.labelcolor": slate, "axes.titlecolor": ink,
                         "axes.titleweight": "bold", "axes.titlesize": 10})
    dest = out / "figures"
    dest.mkdir(exist_ok=True)
    with np.load(out / "evidence" / "focus_maps.npz") as f:
        maps = {k: f[k] for k in f.files}
    with (out / "evidence" / "focus_rounds.csv").open() as f:
        rows = list(csv.DictReader(f))
    audit_maps(maps, rows)
    lookup = {(row["arm"], row["target"], int(row["snr"]), int(row["prefix"])): i
              for i, row in enumerate(rows)}
    subset = [lookup["cl", t, 70, k] for t in EXAMPLES for k in PFX]
    v = maps["variance_before"]
    ic, ib = maps["intensity_cl"], maps["intensity_static"]
    log_c, log_b = 10*np.log10(ic), 10*np.log10(ib)
    dvar = 100 * (maps["variance_static"]-maps["variance_cl"])/v
    data = [maps["estimate"], log_b, log_c, log_c-log_b, dvar]
    mid = N//2
    # Shared ranges across all examples and rounds, covering every shown pixel.
    power_min = np.floor(min(a[subset].min() for a in (log_b, log_c)))
    power_max = np.ceil(max(a[subset].max() for a in (log_b, log_c)))
    xmax = np.ceil(maps["estimate"][subset].max()*10)/10
    dmax, vmax = [max(.01, np.ceil(100*abs(a[subset, :, :, mid]).max()) / 100) for a in data[-2:]]
    field_scale = Normalize(power_min, power_max)
    scales = [Normalize(0, xmax), field_scale, field_scale,
              Normalize(-dmax, dmax), Normalize(-vmax, vmax)]
    labels = ["Estimated χ′", "Static field", "CL-APM field", "Field ratio", "Variance gain"]
    units = ["Contrast", "Mean |E|²  (dB, model units)", "CL / static  (dB)",
             "Extra reduction  (pp)"]
    cmaps = ["viridis", "magma", "magma", "RdBu_r", "RdBu_r"]

    def panel(name, title, pairs):
        n = len(pairs)
        height = 1.65*n + 2.05
        fig = plt.figure(figsize=(10.6, height))
        grids = fig.add_gridspec(n, 5, left=.171, right=.992, top=1-1.12/height,
                                 bottom=.99/height, wspace=.07, hspace=.075)
        fig.text(.021, 1-.28/height, title, size=14, weight="bold", va="center")
        fig.text(.021, 1-.59/height,
                 "70 dB     /     24 codes in 48 s     /     One design state and identical dwell per pair"
                 "     /     XY slice at z = +0.052 λ₀", color=slate, va="center")
        for rr, (target, k) in enumerate(pairs):
            idx = lookup["cl", target, 70, k]
            axes, imgs = [], []
            for c, a in enumerate(data):
                ax = fig.add_subplot(grids[rr, c])
                axes.append(ax)
                imgs.append(ax.imshow(a[idx, :, :, mid].T, origin="lower", interpolation="nearest",
                                      cmap=cmaps[c], norm=scales[c]))
                ax.axis("off")
                if c == 0:
                    ax.add_patch(Rectangle((2.5, 2.5), 6, 6, fill=False, edgecolor="white",
                                           linewidth=1., linestyle="--"))
                if rr == 0:
                    ax.set_title(labels[c], pad=7)
            center = (axes[0].get_position().y0 + axes[0].get_position().y1)/2
            lab = NAMES[target].replace("Eccentric ", "Eccentric\n") if n == 3 else f"Round {rr+1}"
            stat = rows[idx]
            fig.text(.021, center+.33/height, lab, size=10, weight="bold", va="center")
            fig.text(.021, center-.015/height, f"Codes {k+1}–{k+4}", va="center", color=slate)
            fig.text(.021, center-.365/height,
                     f"Δ center share\n{float(stat['center_share_diff_pp']):+.3f} pp",
                     va="center", color=slate, fontsize=8.5, linespacing=1.4)
        for (lo, hi), unit in zip(((0, 0), (1, 2), (3, 3), (4, 4)), units):
            left, right = axes[lo].get_position().x0, axes[hi].get_position().x1
            cax = fig.add_axes((left+.006, .775/height, right-left-.012, .067/height))
            cb = fig.colorbar(imgs[lo], cax=cax, orientation="horizontal")
            cb.locator = MaxNLocator(nbins=4, min_n_ticks=3)
            cb.update_ticks()
            cb.outline.set_visible(False)
            cb.ax.tick_params(labelsize=8, length=2, pad=1.5)
            cb.set_label(unit, fontsize=8.5, labelpad=2)
        fig.text(.021, .10/height, "Dashed square marks the central 6³ region. Red marks higher intensity or a larger variance drop."
                 " Variance uses 64 DCT modes at the current estimate.", fontsize=8, color=slate)
        fig.savefig(dest / (name+".png"), dpi=210)
        plt.close(fig)

    panel("focus", "How the last four switch codes redistribute the field",
          [(t, 20) for t in EXAMPLES])
    for t in EXAMPLES:
        panel(f"focus_{t}", NAMES[t] + "   /   Four rounds of adaptive illumination",
              [(t, k) for k in PFX])

    for arm, heading, stem in [("cl", "D-optimal", "focus_trajectory"),
                                ("roi", "Edge-weighted A-optimal", "focus_trajectory_roi")]:
        fig = plt.figure(figsize=(10.7, 6.1))
        gs = fig.add_gridspec(2, 4, top=.796, bottom=.154, left=.203, right=.984,
                              hspace=.37, wspace=.13)
        fig.text(.017, .95, f"{heading} selection versus static illumination", size=14, weight="bold")
        fig.text(.017, .902, "Four decisions after the first eight codes     /     Same CL prefix and noise level"
                 "     /     Values show adaptive minus static", color=slate)
        fields = ["center_share_diff_pp", "center_var_drop_diff_pp",
                  "edge_var_drop_diff_pp", "uncertain_var_drop_diff_pp"]
        headers = ["Field share\nCenter", "Variance drop\nCenter",
                   "Variance drop\nStrongest gradients", "Variance drop\nMost uncertain"]
        matrices = np.asarray([[[[float(rows[lookup[arm, t, snr, k]][field]) for k in PFX]
                                for t in TARGETS] for snr in (70, 80)] for field in fields])
        for c, (matrix, head) in enumerate(zip(matrices, headers)):
            vmax = max(.005, np.ceil(abs(matrix).max()*1000) / 1000)
            for i, snr in enumerate((70,80)):
                ax = fig.add_subplot(gs[i,c])
                im = ax.imshow(matrix[i], cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                               aspect="auto", interpolation="none")
                if i == 0:
                    ax.set_title(head, fontsize=9.5, pad=7)
                for a in range(6):
                    for b in range(4):
                        value = matrix[i, a, b]
                        label = (f"{value:+.3f}" if c == 0 else f"{value:+.2f}")
                        if c == 0 and abs(value) < .0005:
                            label = f"{value:+.4f}".replace("0.", ".")
                        ax.text(b, a, label, color="white" if abs(value) > .55*vmax else ink,
                                va="center", ha="center", fontsize=7.7 if c == 0 else 8.3)
                ax.set_yticks(range(6), [NAMES[t] for t in TARGETS] if c == 0 else [])
                ax.set_xticks(range(4), [str(k+4) for k in PFX])
                ax.tick_params(length=0, labelsize=8.4, pad=4)
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if c == 0:
                    pos = ax.get_position()
                    fig.text(.019, (pos.y0+pos.y1)/2, f"{snr} dB", va="center",
                             rotation=90, weight="bold", color=ink)
            pos = ax.get_position()
            cax = fig.add_axes((pos.x0+.006, .075, pos.width-.012, .011))
            cb = fig.colorbar(im, cax=cax, orientation="horizontal")
            cb.locator = MaxNLocator(nbins=4, min_n_ticks=3)
            cb.update_ticks()
            cb.outline.set_visible(False)
            cb.ax.tick_params(labelsize=8, length=2, pad=1.5)
        fig.text(.017, .010, "Column ticks show total codes acquired. Cells give percentage-point differences"
                 " for the last batch only. The two rightmost regions each cover 25% of voxels.",
                 color=slate, size=8.2)
        fig.savefig(dest / (stem+".png"), dpi=210)
        plt.close(fig)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--legal", type=Path, default=RUN / "legal")
    a.add_argument("--out", type=Path, default=HERE)
    a.add_argument("--render-only", action="store_true")
    args = a.parse_args()
    if not args.render_only:
        run(args.legal, args.out)
    render(args.out)
