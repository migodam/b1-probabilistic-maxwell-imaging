"""Verify the projected-spectrum differential against independent direct solves."""
import json

import numpy as np

from replay import DATA, REVIEW, DiskReplay, archive, relative


def main():
    obs = "mimo_s2d_005__r24__n03__random.npz"
    public = archive(DATA / "public" / obs)
    heldout = archive(DATA / "heldout" / obs)
    d = archive(DATA / "oracle" / obs)["d_true"]
    m = archive(DATA / "truth" / "s2d_005.npz")["chi_coarse"]
    engine = DiskReplay(public, heldout)
    b, _, k, _, total, _ = engine.replay(m, d, evaluate_total=True)
    interior = total @ (k * engine.c)
    rng = np.random.default_rng(55879)
    results = []
    for kind in ("material", "complex_load", "combined"):
        dm = rng.normal(size=m.shape) * (m > .1) if kind != "complex_load" else np.zeros_like(m)
        dd = rng.normal(size=len(d)) + 1j * rng.normal(size=len(d)) if kind != "material" else np.zeros_like(d)
        dm /= max(np.linalg.norm(dm), 1.)
        dd /= max(np.linalg.norm(dd), 1.)
        change_h = engine.coeff * ((dm.ravel()[:, None] * interior).T @ interior)
        change_d = (engine.c[:, None] * k) @ (dd[:, None] * k) * engine.c
        derivative = 1j * engine.a * (change_h - change_d)
        steps = (1e-3, 1e-4, 1e-5, 1e-6)
        discrepancies = []
        for eps in steps:
            p = engine.replay(m + eps * dm, d + eps * dd)[0]
            n = engine.replay(m - eps * dm, d - eps * dd)[0]
            numerical = (p - n) / (2 * eps)
            discrepancies.append(relative(numerical - derivative, derivative))
        results.append(dict(direction=kind, steps=steps, relative_differences=discrepancies,
                            base_wave_frobenius=float(np.linalg.norm(b))))
    (REVIEW / "directional_audit.json").write_text(json.dumps(results, indent=2) + "\n")
    if max(min(r["relative_differences"]) for r in results) > 1e-7:
        raise ValueError("raw power-wave derivative not reproduced")


if __name__ == "__main__":
    main()
