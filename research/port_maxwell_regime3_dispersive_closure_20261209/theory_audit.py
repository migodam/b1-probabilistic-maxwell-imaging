"""Offline mechanism audit with exact charts and passive broadband counterexamples."""

import argparse
import csv
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "port_maxwell_hardware_bench_20261209"))
from calibration import Chart, embedded, recover_series, series_delta
from circuit_twin import CORNERS, R_DIFF, Circuit, make_board, resistor_fixture

FREQUENCIES = np.linspace(.5e9, 4e9, 141)
MODELS = (
    ("ideal_series", None, 1.0),
    ("original", 1.0, 1.0),
    ("constant_permittivity", 1.0, 0.0),
    ("half_electrical_length", .5, 1.0),
    ("quarter_electrical_length", .25, 1.0),
    ("longer_electrical_length", 1.25, 1.0),
)


@contextmanager
def line_variant(length_scale, dispersion_scale):
    """Change only the transmission line stamps, preserving the parent's circuits."""
    line = Circuit.line

    def variant(circuit, a, b, mm, z=50, eps0=2.78, dispersion=.10, loss_scale=1.):
        line(circuit, a, b, mm * length_scale, z, eps0, dispersion * dispersion_scale,
             loss_scale / length_scale)

    with patch.object(Circuit, "line", variant):
        yield


def boards(n, length, dispersion):
    if length is None:
        through = np.eye(n) / (.06 / 50.)
        switched = np.eye(n) / (R_DIFF / 50.)
        return tuple(np.block([[y, -y], [-y, y]]) for y in (through, switched))
    with line_variant(length, dispersion):
        return tuple(
            make_board(FREQUENCIES, n, state, CORNERS["nominal"])
            for state in ("off", "series")
        )


def symmetric_basis(n):
    indices = np.triu_indices(n)
    basis = np.zeros((len(indices[0]), n, n))
    for element, i, j in zip(basis, *indices, strict=True):
        element[i, j] = element[j, i] = 1. if i == j else 1 / np.sqrt(2)
    return basis


def transfers(board, load):
    n = load.shape[-1]
    d = board[..., n:, n:]
    c = board[..., n:, :n]
    return np.linalg.solve(d + load, c).swapaxes(-1, -2)


def differential(n, a, b, u):
    """Compute phase cancellation on the least-sensitive symmetric perturbation."""
    basis = symmetric_basis(n)
    ta, tb = transfers(a, u), transfers(b, u)
    from_a = ta[:, None] @ basis @ ta[:, None].swapaxes(-1, -2)
    from_b = tb[:, None] @ basis @ tb[:, None].swapaxes(-1, -2)
    r_a = np.einsum("xij,fmij->fxm", basis, from_a)
    r_b = np.einsum("xij,fmij->fxm", basis, from_b)
    _, singular, vh = np.linalg.svd(r_b - r_a)
    h = vh[:, -1, :].conj()[..., None]
    v_a, v_b = r_a @ h, r_b @ h
    align = np.einsum("fij,fij->f", v_a.conj(), v_b)
    norm_a, norm_b = np.linalg.norm(v_a, axis=1).ravel(), np.linalg.norm(v_b, axis=1).ravel()
    mode = np.linalg.eigvals(np.linalg.solve(ta, tb))
    top = np.triu_indices(n)
    products = (mode[:, :, None] * mode[:, None, :])[:, *top]
    gaps = abs(1 - products)
    closest = products[np.arange(len(mode)), np.argmin(gaps, axis=-1)]
    return {
        "jacobian_min": singular[:, -1],
        "jacobian_max": singular[:, 0],
        "aligned_arm_phase_deg": np.angle(align, deg=True),
        "aligned_arm_cosine": align.real / (norm_a * norm_b),
        "aligned_arm_gain_B_over_A": norm_b / norm_a,
        "critical_product_gap": np.min(gaps, axis=-1),
        "critical_product_phase_deg": np.angle(closest, deg=True),
        "critical_product_amplitude": abs(closest),
    }


def exact_oracle_chart_candidates(n, a, b, u):
    """Known chart, noiseless wave; no target-based optimizer initial state."""
    identity = np.eye(n)
    ref = embedded(a, u)
    delta = series_delta(a, b, u)
    charts = (Chart(-identity, np.sqrt(2) * identity, identity + offset) for offset in ref)
    for k, chart in enumerate(charts):
        estimate, audit = recover_series(
            chart, chart.apply(delta[k]), a[k], b[k], identity * R_DIFF / 50.
        )
        yield {
            "oracle_competing": int(audit["distinct_competitive_passive_candidate"]),
            "oracle_fit_passive": int(audit["strictly_passive"]),
            "oracle_estimate_rel": np.linalg.norm(estimate - u[k]) / np.linalg.norm(u[k]),
            "oracle_root_distance_rel": audit["max_relative_passive_candidate_distance"],
        }


def exact_passive_example():
    """Different positive-real, smoothly dispersed DUTs and p shunts, equal A/B raw waves."""
    f = FREQUENCIES
    # Scaling a conductance stamp by 1+s*tau adds a passive capacitor
    # in parallel with each resistor (tau=60 ps).
    alpha = 1. + 2j * np.pi * f * 60e-12
    a = np.array([[1., -1.], [-1., 2.]])
    b = np.array([[1., -.8], [-.8, 1.]])
    c = np.array([[1.15, -.9], [-.9, 1.3]])
    p = 1.
    y_true, y_other = 2., 53/11

    def f_load(board, u):
        return board[0, 0] - board[0, 1]**2 / (board[1, 1] + u)

    p_other = p + f_load(a, y_true) - f_load(a, y_other)
    observed = {}
    for name, board in zip("ABC", (a, b, c), strict=True):
        inp_true = alpha * (p + f_load(board, y_true))
        inp_other = alpha * (p_other + f_load(board, y_other))
        s_true = (1 - inp_true) / (1 + inp_true)
        s_other = (1 - inp_other) / (1 + inp_other)
        observed[name] = float(np.max(abs(s_true - s_other)))
    return {
        "arms_normalized_conductance": [board.tolist() for board in (a, b, c)],
        "min_arm_conductance_eigenvalue": min(np.linalg.eigvalsh(z)[0] for z in (a, b, c)),
        "parallel_rc_tau_seconds": 60e-12,
        "bare_y_conductances": [y_true, y_other],
        "upstream_shunt_conductances": [p, p_other],
        "bare_y_relative_difference": (y_other - y_true) / y_true,
        "maximum_absolute_complex_wave_difference": observed,
    }


def plot_mechanism(rows, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    display = {
        "ideal_series": ("Ideal series", "#4a5968", "--"),
        "original": ("Original board", "#922c44", "-"),
        "constant_permittivity": ("Constant permittivity", "#b67618", ":"),
        "half_electrical_length": ("Half line phase", "#177e73", "-"),
        "longer_electrical_length": ("125% line phase", "#536aad", "-."),
    }
    folder.mkdir(exist_ok=True, parents=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8), sharex="col", layout="constrained")
    f = FREQUENCIES / 1e9
    for col, n in enumerate((2, 4)):
        for model, (label, color, ls) in display.items():
            selected = [r for r in rows if r["ports"] == n and r["model"] == model]
            tangent = np.asarray([r["jacobian_min"] for r in selected]).reshape(3, len(f))
            axes[0, col].plot(f, np.min(tangent, axis=0), color=color, ls=ls, label=label)
            if "oracle_competing" in selected[0]:
                flags = np.asarray([r["oracle_competing"] for r in selected]).reshape(3, len(f))
                axes[1, col].step(f, np.sum(flags, axis=0), color=color, ls=ls, where="mid")
        axes[0, col].set(title=f"{n}-port board, same three DUTs", yscale="log")
        axes[1, col].set(xlabel="Frequency (GHz)", yticks=range(4), ylim=(-.12, 3.25))
        for ax in axes[:, col]:
            ax.set_xlim(f[0], f[-1])
            ax.grid(alpha=.24, which="both")
    axes[0, 0].set_ylabel("Weakest admittance Jacobian singular value")
    axes[1, 0].set_ylabel("DUTs with a second passive root")
    axes[0, 0].legend(frameon=False, fontsize=9)
    if "oracle_competing" in rows[0]:
        fig.savefig(folder / "branch_mechanism.png", dpi=180)
        fig.savefig(folder / "branch_mechanism.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "evidence")
    parser.add_argument("--with-roots", action="store_true",
                        help="independently enumerate the parent's candidate starts with a noiseless exact chart")
    parser.add_argument("--figures", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    rows = []
    for n in (2, 4):
        for model, length, dispersion in MODELS:
            a, b = (np.broadcast_to(board, (len(FREQUENCIES), 2*n, 2*n))
                    for board in boards(n, length, dispersion))
            for seed in range(3):
                u = resistor_fixture(FREQUENCIES, n, seed, True)
                tangent = differential(n, a, b, u)
                roots = exact_oracle_chart_candidates(n, a, b, u) if args.with_roots else iter(
                    {} for _ in FREQUENCIES)
                for k, (f, diagnostic) in enumerate(zip(FREQUENCIES, roots, strict=True)):
                    rows.append({"ports": n, "dut": seed+1, "model": model,
                                 "frequency_ghz": f / 1e9,
                                 **{key: val[k] for key, val in tangent.items()},
                                 **diagnostic})
    with (args.output / "theory_sensitivity.csv").open("w", newline="") as stream:
        csv_rows = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        csv_rows.writeheader()
        csv_rows.writerows(rows)
    (args.output / "theory_passive_example.json").write_text(
        json.dumps(exact_passive_example(), indent=2) + "\n", encoding="utf-8"
    )
    if args.with_roots:
        plot_mechanism(rows, args.figures)


if __name__ == "__main__":
    main()
