"""Warning from public reference standards and anonymous load-specific waves."""

import argparse
from pathlib import Path

import numpy as np

R0 = 50.0


def impedance(s):
    i = np.eye(s.shape[-1])
    return R0 * (2 * np.linalg.solve(i - s, np.broadcast_to(i, s.shape)) - i)


def scattering(z):
    i = np.eye(z.shape[-1])
    return i - 2 * R0 * np.linalg.solve(z + R0 * i, np.broadcast_to(i, z.shape))


def port_prediction(s, gamma, nchain=3):
    d = np.eye(s.shape[-1], nchain)
    return np.linalg.solve(np.eye(s.shape[-1]) - s @ gamma, s @ d)[:nchain]


def symmetric(s):
    return (s + np.swapaxes(s, -1, -2)) / 2


class Diagnosis:
    def __init__(self, calibration):
        self.base = impedance(symmetric(calibration["blank"]))
        self.library = impedance(symmetric(calibration["library"])) - self.base[:, None, :, :]
        self.uu = np.triu_indices(self.base.shape[-1], 1)
        self.shape0 = self.library[0, :, self.uu[0], self.uu[1]].T
        n0 = np.linalg.norm(self.shape0, axis=1) ** 2
        self.library_norm_sq = n0
        repeats = impedance(symmetric(calibration["blank_repeats"])) - self.base
        repeat_norm = np.linalg.norm(repeats[:, 1, self.uu[0], self.uu[1]], axis=1) * np.sqrt(2)
        self.observable_floor = 4 * float(np.quantile(repeat_norm, .95))

    def fit_first(self, delta):
        probe = delta[self.uu]
        d2 = self.library_norm_sq - 2 * np.real(self.shape0.conj() @ probe)
        return int(np.argmin(d2))

    def score(self, matched, held, gamma):
        s = symmetric(matched)
        z = impedance(s)
        delta = z - self.base
        fit = self.fit_first(delta[0])
        prediction = self.library[:, fit]
        missing = delta[1][self.uu] - prediction[1][self.uu]
        fit_signal = np.linalg.norm(prediction[1][self.uu]) * np.sqrt(2)
        reserved_err = np.linalg.norm(missing) * np.sqrt(2)
        training_err = np.linalg.norm(delta[0][self.uu] - prediction[0][self.uu]) * np.sqrt(2)

        # Use only the observed diagonal at 460 MHz to absorb any local drift.
        # The entire off-diagonal prediction was selected at 400 MHz.
        zbase = self.base[1].copy()
        np.fill_diagonal(zbase, z[1].diagonal())
        zpredict = zbase + prediction[1] - np.diag(prediction[1].diagonal())
        measured_load = held[1]
        forecast = port_prediction(scattering(zpredict), gamma[1])
        null = port_prediction(scattering(zbase), gamma[1])
        raw_scale = max(np.linalg.norm(forecast - null), self.observable_floor / (2 * R0))
        network = port_prediction(s[1], gamma[1])
        return (fit, reserved_err / max(fit_signal, self.observable_floor),
                np.linalg.norm(measured_load - forecast) / raw_scale,
                np.linalg.norm(measured_load - network) / np.linalg.norm(measured_load),
                fit_signal, training_err, reserved_err)


def process(calibration_path, observed_path, output):
    with np.load(calibration_path) as cal, np.load(observed_path) as obs:
        pair = Diagnosis(cal)
        rows = np.array([pair.score(s, y, obs["holdout_gamma"])
                         for s, y in zip(obs["matched"], obs["held"])])
        np.savez_compressed(output, id=obs["id"], prototype=rows[:, 0].astype(int),
                            score=rows[:, 1], raw_task=rows[:, 2], same_network=rows[:, 3],
                            fit_signal_ohm=rows[:, 4], train_error_ohm=rows[:, 5],
                            reserved_error_ohm=rows[:, 6], blank_floor_ohm=pair.observable_floor)
        print(f"{observed_path.name}: sealed {len(rows)} online forecasts, floor={pair.observable_floor:.5g} Ω", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("calibration", type=Path)
    cli.add_argument("observed", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--threshold", type=float, help="Frozen cutoff from an independent development cohort.")
    args = cli.parse_args()
    process(args.calibration, args.observed, args.output)
    if args.threshold is not None:
        with np.load(args.output) as scored:
            np.savez_compressed(args.output.with_name(args.output.stem + "_decisions.npz"), id=scored["id"],
                                score=scored["score"], cutoff=args.threshold, warning=scored["score"] >= args.threshold)
