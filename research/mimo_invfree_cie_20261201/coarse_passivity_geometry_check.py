"""Post-run fixed-map diagnostic of the coarse disk/point radiation mismatch."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.special import jv

FLAGGED_STATES = (
    ("predictions_native", "mimo_new_eccentric_shell__r24__n01__empty_tuned", "oracle_native", ""),
    ("predictions_native", "mimo_new_eccentric_shell__r24__n03__empty_tuned", "oracle_native", ""),
    ("predictions_core", "mimo_new_eccentric_shell__r24__n03__empty_tuned", "implicit", "half_"),
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output = []
    for folder, obs, arm, prefix in FLAGGED_STATES:
        with np.load(args.root / "data" / "public" / f"{obs}.npz", allow_pickle=False) as public:
            width, side, k = [float(public[key]) for key in
                              ("domain_width", "coarse_side", "wavenumber")]
            c = public["rx_coupling"]
            goo = public["Goo"]
        with np.load(args.root / folder / obs / f"{arm}.npz", allow_pickle=False) as pred:
            h, d, saved_k = [pred[prefix + name] for name in ("H_pred", "d", "K_pred")]
        disk_kr = k * width / side / np.sqrt(np.pi)
        q = 2 * jv(1, disk_kr) / disk_kr
        gain = c[:, None] * c
        eye = np.eye(len(d))
        corrected_k = solve(np.diag(d) - goo - q * h, eye, check_finite=False)
        original = np.linalg.norm(eye + 1j * gain * saved_k, 2)
        corrected = np.linalg.norm(eye + 1j * gain * corrected_k, 2)
        output.append(dict(obs=obs, arm=arm, prefix=prefix, q=float(q),
                           original_S_norm=float(original), matched_cross_G_S_norm=float(corrected)))
    args.output.write_text(json.dumps({
        "intervention": "At fixed saved chi and d, multiply the coarse cross Green in each "
                        "direction by sqrt(q), so saved H(B) is changed to q H(B); no new fit "
                        "or score recomputation.",
        "q": "2 J_1(k h / sqrt(pi)) / (k h / sqrt(pi))",
        "results": output,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
