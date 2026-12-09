"""Plot the reduced board and three-state wall evidence without changing fit outputs."""

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hardware_switches import HERE, OUT


def figure(root):
    root.mkdir(exist_ok=True, parents=True)
    phase_a = json.loads((OUT/"phase_a.json").read_text())
    states = json.loads((OUT/"switch_networks.json").read_text())
    fig, (raw, gamma) = plt.subplots(1, 2, figsize=(8.5, 3.3), layout="constrained")
    cases = ((0., 0.), (2., 0.), (10., 0.), (0., .2))
    for j, (cap, drift) in enumerate(cases):
        selected = [r for r in phase_a["rows"] if (r["bypass_ff"], r["r_on_drift_pct"]) == (cap, drift)]
        for i, (key, label, color) in enumerate((
            ("stale_solt", "Stale SOLT", "#aa5e42"), ("native", "Native 5+1", "#2e617e"),
        )):
            positional = j+(-.12, .12)[i]
            y = [r[key]["worst_hold_pct"] for r in selected]
            raw.scatter(np.full(len(y), positional), y, c=color, s=18, label=label if j == 0 else None)
    raw.axhline(2, color=".5", lw=.8, ls="--")
    raw.text(.02, 2.17, "2% gate", transform=raw.get_yaxis_transform(), fontsize=8, color=".4")
    raw.set(yscale="log", xticks=range(len(cases)),
            xticklabels=("Nominal", "2 fF", "10 fF", "0.2% Ron"),
            ylabel="Worst held raw-wave error (%)", title="Two-port reduction, 3 RLC DUTs")
    raw.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1., .68))
    th = np.linspace(0, 2*np.pi, 121)
    gamma.plot(np.cos(th), np.sin(th), color=".7", lw=.8)
    gamma.axhline(0, color=".85", lw=.55)
    gamma.axvline(0, color=".85", lw=.55)
    for marker, color, device in zip(("s", "o", "^"), ("#2e617e", "#a9662a", "#64865d"),
                                     ("PE42430", "PE42440", "PE42540"), strict=True):
        result = next(r for r in states if r["frequency_ghz"] == 3 and r["device"] == device
                      and r["topology"] == "open_short_match")
        xy = np.asarray(result["gamma"])
        gamma.scatter(*xy.T, color=color, s=32, marker=marker, label=device)
    gamma.set(xlim=(-1.08, 1.1), ylim=(-1.05, 1.05), aspect="equal",
              xlabel="Real Γ", ylabel="Imaginary Γ", title="Three wall states at 3.0 GHz")
    gamma.legend(frameon=False, fontsize=8, loc="lower right")
    for format_name in ("png", "pdf"):
        fig.savefig(root/f"hardware_circuits.{format_name}", dpi=240)
    plt.close(fig)

    with (root/"switch_parameters.csv").open("w") as output:
        writer = csv.writer(output)
        writer.writerow(("device", "frequency_ghz", "external_termination", "state",
                         "gamma_re_minus_iwt", "gamma_im_minus_iwt", "through_loss_db",
                         "abcd_b_re_ohm_plus_iwt", "abcd_b_im_ohm_plus_iwt", "loss_only_series_eq_ohm",
                         "min_off_isolation_db", "max_off_isolation_db", "min_state_spacing",
                         "raw_vendor_max_singular", "reciprocal_passive_correction_rel", "sha256"))
        for row in states:
            for k, name in enumerate(("open", "short", "match_or_reactive")):
                separation = row["min_state_distance"]
                g = row["gamma"][k]
                isolation = row["isolation_db_all_off_throws"][k]
                b = row["abcd_b_ohm_plus_time"][k]
                writer.writerow((row["device"], row["frequency_ghz"], row["topology"], name,
                                 *g, row["insertion_db"][k], *b, row["pure_series_matched_loss_eq_ohm"][k],
                                 min(isolation), max(isolation), separation,
                                 row["raw_s_max_singular"], row["passive_reciprocal_correction_rel"],
                                 row["archive_sha256"]))


if __name__ == "__main__":
    figure(HERE/"hardware_figures")
