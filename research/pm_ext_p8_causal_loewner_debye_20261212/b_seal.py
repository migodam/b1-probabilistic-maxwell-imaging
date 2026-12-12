"""Check the 12 legal-input runs before making the offline score available."""
from b_fit import BASE, CASES, FREQ, GRID, IX, METHODS, N, R, RUN, contract, debye
import json
import numpy as np


def inspect(case, method, path):
    key = f"{case}_{method}"
    trace = RUN / "trace"
    logs = [json.loads(l) for l in (trace / f"{key}.jsonl").read_text().splitlines()]
    meta = json.loads((trace / f"{key}.json").read_text())
    expected = {"eps": (5, N, N, N), "coded": (4, 24, 4, 4), "h1": (4, 24, 2, 4),
                "h2": (24, 4, 4), "h12": (24, 2, 4)}
    if method == "debye":
        expected["theta"] = (3, N, N, N)
    if method == "ind":
        expected["h2_flat"] = (24, 4, 4)
    with np.load(path, allow_pickle=False) as a:
        for name, shape in expected.items():
            if a[name].shape != shape or not np.all(np.isfinite(a[name])):
                raise ValueError(f"{key}: invalid {name}")
        for name in ("wall_s", "cpu_s", "prediction_s", "prediction_cpu_s"):
            if not np.isfinite(a[name]) or a[name] <= 0:
                raise ValueError(f"{key}: invalid cost {name}")
        coeff, coded = a["eps"], a["coded"]
        if method == "debye":
            np.testing.assert_allclose(coeff, [debye(a["theta"], f) for f in FREQ],
                                       rtol=1e-10, atol=1e-10)
            if np.any(a["theta"][1:] < -1e-12) or np.any(a["theta"][0] < 1. - 1e-12):
                raise ValueError(f"{key}: invalid dispersive parameters")
        elif method == "const":
            np.testing.assert_allclose(coeff, np.broadcast_to(coeff[0], coeff.shape))
        else:
            t = np.array(FREQ[:4])
            # Independent scalar complex linear regression, with a bounded extension.
            design = np.column_stack((np.ones_like(t), t))
            line = np.linalg.lstsq(design, coeff[:4].reshape(4, -1), rcond=None)[0]
            raw = line[0] + FREQ[-1] * line[1]
            projected = np.clip(raw.real, 1., BASE*9) + 1j * np.clip(raw.imag, 0., BASE*5)
            np.testing.assert_allclose(coeff[-1].ravel(), projected, atol=1e-9, rtol=1e-9)
        if np.min(coeff.imag) < -1e-12 or np.min(coeff.real) < 1. - 1e-12:
            raise ValueError(f"{key}: unphysical complex permittivity")
    inactive = np.max(np.abs(GRID), axis=1) > 0.52
    np.testing.assert_allclose(coeff.reshape(5, -1)[:, inactive], BASE)
    if (meta["stop"] != "frequency_candidate_cap" or
            sum(len(z["frequency_indices"]) for z in logs) != 72):
        raise ValueError(f"{key}: incomplete run")
    slots = [sum(i in z["frequency_indices"] for z in logs) for i in range(4)]
    if slots != [21, 21, 15, 15]:
        raise ValueError(f"{key}: unequal frequency budget {slots}")
    residuals = [a["max_original_residual"] for rec in logs for a in rec["audits"]]
    pred = [rec["audit"]["max_original_residual"] for rec in meta["prediction_checks"]]
    if max(residuals + pred) > 3e-6 or not np.all(np.isfinite(residuals + pred)):
        raise ArithmeticError(f"{key}: VIE audit")
    # Recompute the final training objective from an independent probe-inclusive solve.
    with np.load(RUN / "legal" / f"{case}.npz", allow_pickle=False) as legal:
        delta = contract.take_upper(coded - legal["coded_70"]) / float(legal["coded_sigma_70"])
    chi = (coeff[:4].reshape(4, -1)[:, IX] / BASE - 1.).T
    value = float(np.vdot(delta, delta).real + np.vdot(chi, R @ chi).real)
    terminal = {tuple(z["frequency_indices"]): z["best_cost"] for z in logs}
    selected = sum(terminal.values()) if method == "ind" else terminal[tuple(range(4))]
    rel = abs(value - selected) / max(1., selected)
    if not np.isfinite(value) or rel > 1e-3:
        raise ArithmeticError(f"{key}: training replay {value} versus selected {selected}")
    return dict(key=key, train_replayed=value, train_selected=selected, train_relative_gap=rel,
                max_train_vie=max(residuals), max_prediction_vie=max(pred), slots=slots,
                failed_trials=meta["failed"], accepted=meta["accepted"])


def main():
    names, checks = [], []
    for case in CASES:
        for method in METHODS:
            relative = f"predictions/{case}_{method}.npz"
            checks.append(inspect(case, method, RUN / relative))
            names.append(relative)
    seal = dict(complete=True, files=names, audits=checks)
    path = RUN / "sealed.json"
    if path.exists():
        prior = json.loads(path.read_text())
        if prior["files"] != names or prior.get("complete") is not True:
            raise ValueError("Existing seal incompatible with expected inventory")
    else:
        contract.write_json(path, seal)
    print(f"12 predictions, max replay gap {max(q['train_relative_gap'] for q in checks):.3g}, "
          f"max VIE residual {max(max(q['max_train_vie'], q['max_prediction_vie']) for q in checks):.3g}")


if __name__ == "__main__":
    main()
