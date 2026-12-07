"""Replay the eight Fisher spectra from saved derivatives and redraw the figure."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent


def remove_columns(columns, response):
    basis, values, _ = np.linalg.svd(columns, full_matrices=False)
    rank = np.count_nonzero(values > values[0] * 1e-10)
    return response - basis[:, :rank] @ (basis[:, :rank].T @ response), rank


def verify(report):
    largest_error = 0.
    groups = {"base": ("base",), "repeat": ("base", "base"),
              "historic_new": ("base", "historic_new"), "oblique": ("base", "oblique")}
    with np.load(HERE / "thin_layer_raw.npz", allow_pickle=False) as arrays:
        for h in (1 / 16, 1.):
            for name, acquisition in groups.items():
                expected = report["finite_profiles"][f"{h:g}_{name}"]
                jac = np.vstack([arrays[f"{group}_{h:g}_jac"] for group in acquisition])
                proxy = np.vstack([arrays[f"{group}_{h:g}_proxy"] for group in acquisition])
                target, nuisance = jac[:, :3], jac[:, 3:]
                restricted, rank = remove_columns(nuisance, target)
                if rank != expected["nuisance_rank"]:
                    raise AssertionError((name, h, rank))
                singular = np.linalg.svd(restricted, compute_uv=False)
                full, _ = remove_columns(np.column_stack((nuisance, target[:, 1:])), target[:, 0])
                normal, _ = remove_columns(np.column_stack((nuisance, proxy[:, 1:])), proxy[:, 0])
                alignment = abs(full @ normal) / (np.linalg.norm(full) * np.linalg.norm(normal))
                values = np.r_[singular, np.linalg.norm(full), np.linalg.norm(normal), alignment]
                old = np.r_[expected["singular"], expected["log_thick_efficient_amplitude"],
                            expected["normal_template_eff_norm"], expected["normal_vs_finite_alignment"]]
                np.testing.assert_allclose(values, old, rtol=1e-9, atol=1e-11)
                largest_error = max(largest_error, float(max(abs(values - old))))
        for name in ("base", "historic_new"):
            net = arrays[f"{name}_1_wave"]
            indices = np.triu_indices(len(net))
            for wave, item in (("mfs_clean", "clean_receive_sigma"), ("noisy", "noisy_receive_sigma")):
                old = arrays[f"{name}_historic_{wave}"]
                score = np.sqrt(np.mean(abs(net[indices] - old) ** 2)) / report["proper_complex_sigma"]
                np.testing.assert_allclose(score, report["comparison_to_saved_MFS"][name][item], rtol=1e-11)
    return largest_error


def plot(report, pair):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    h = np.array([row["h"] for row in pair["old_compensated"]])
    labels = ("1/32", "1/16", "1/8", "1/4", "1/2", "1")
    blue, red, grey = "#13678a", "#b84d29", "#626972"
    for key, label, color, fmt in (("base", "Original frequency", blue, "o-"),
                                   ("historic_new", "1.30 × frequency", red, "s-")):
        samples = report["curves"][key]["8"][1:]
        axes[0].plot(h, [row["remainder_sigma"] for row in samples], fmt, color=color, label=label)
    axes[0].axhline(1, ls=":", color=grey, lw=1.2, label="One complex-wave σ")
    axes[0].set_title("(a) Full-wave error of the thin sheet", loc="left")
    axes[0].set_ylabel("RMS per reciprocal wave / σ")
    data = pair["old_compensated"]
    axes[1].plot(h, [r["exact_pair_rms_sigma"] for r in data], "o-", color=blue, label="Full Maxwell")
    axes[1].plot(h, [r["normal_predicted_rms_sigma"] for r in data], "s--", color=red,
                 label="First-order normal response")
    axes[1].set_title("(b) Matched tangential polarization", loc="left")
    axes[1].set_ylabel("Pair difference per wave / σ")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(h, labels)
        ax.set_xlabel("Fraction of original shell thickness")
        ax.grid(axis="y", which="major", alpha=.22)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.savefig(HERE / "thin_layer.png", dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    ledger = json.loads((HERE / "thin_layer.json").read_text())
    compensation = json.loads((HERE / "compensated_pair.json").read_text())
    deviation = verify(ledger)
    plot(ledger, compensation)
    print(f"Replayed 8 conditional spectra and 4 stored-wave scores; largest absolute spectrum/decomposition error {deviation:.3g}.")
