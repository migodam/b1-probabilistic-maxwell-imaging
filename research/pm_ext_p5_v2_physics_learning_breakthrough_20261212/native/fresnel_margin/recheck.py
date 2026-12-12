"""Portable scalar check of the published geometry. Only Python's standard library."""
import cmath
import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["target"], row["selection"], row["reference"]


def close(x, y):
    if not abs(x-y) < 1.e-11:
        raise ValueError(f"Mismatch: {x}, {y}")


def corr(row):
    return complex(float(row["Re_c_over_Y"]), float(row["Im_c_over_Y"]))


def main():
    data, tones, gains, ties = map(rows, ("margins.csv", "tone_terms.csv", "gain_errors.csv", "witnesses.csv"))
    assert len(data) == len(set(map(key, data))) == 10
    assert (len(tones), len(gains), len(ties)) == (30, 40, 39)
    for row in data:
        block = [u for u in tones if key(u) == key(row)]
        assert {u["MHz"] for u in block} == {"7500", "7750", "8000"}
        assert all(int(u["n"]) == 2187 for u in block)
        n = {u["MHz"]: float(u["Y_fraction"]) for u in block}
        c = {u["MHz"]: corr(u) for u in block}
        A = float(row["A_over_Y"])
        S = float(row["base_error"])**2 - float(row["new_error"])**2
        close(sum(n.values()), 1)
        close(sum(c.values()), corr(row))
        close(sum(float(u["S_over_Y"]) for u in block), S)
        close(S, float(row["S_over_Y"]))
        close(S, A+2*corr(row).real)
        close(100*(float(row["base_error"])-float(row["new_error"])), float(row["difference_pp"]))
        sep = float(row["separation"])
        alpha = float(row["additive_coefficient"])
        close(alpha, -S/(2*sep**2))
        radii = {"additive": abs(S)/(2*sep)}
        check = {"additive": lambda t: S+2*t*alpha*sep**2}
        close(radii["additive"], float(row["absolute_radius"]))
        for model in ("common_gain", "per_tone_gain"):
            sub = [u for u in gains if key(u) == key(row) and u["model"] == model]
            coeff = {u["MHz"]: complex(float(u["error_real"]), float(u["error_imag"])) for u in sub}
            group, weights = ({"all": sum(c.values())}, {"all": 1.}) if model == "common_gain" else (c, n)
            assert group.keys() == coeff.keys()
            denom = sum(abs(z)**2/weights[f] for f, z in group.items())
            r = abs(S)/(2*math.sqrt(denom))
            close(r, float(row[model+"_radius"]))
            close(r*r, sum(abs(coeff[f])**2*w for f, w in weights.items()))
            shift = 2*sum((z*coeff[f]).real for f, z in group.items())
            radii[model] = r
            check[model] = lambda t, delta=shift: S+t*delta
        z = sum(c.values())
        close(A-2*abs(z), float(row["phase_min_S_over_Y"]))
        close(A+2*abs(z), float(row["phase_max_S_over_Y"]))
        assert (row["phase_reachable"] == "True") == (abs(A) <= 2*abs(z))
        if abs(A) <= 2*abs(z):
            # Independent solution via q = tan(theta/2), giving a real quadratic.
            a, b, h = A-2*z.real, -4*z.imag, A+2*z.real
            roots = sorted((2*math.atan((-b+k*math.sqrt(b*b-4*a*h))/(2*a)) for k in (-1, 1)), key=abs)
            theta = roots[0]
            close(math.degrees(theta), float(row["phase_signed_deg"]))
            close(math.degrees(roots[1]), float(row["phase_other_deg"]))
            radii["phase"] = abs(cmath.exp(1j*theta)-1)
            close(radii["phase"], float(row["phase_radius"]))
            check["phase"] = lambda t: A+2*(z*cmath.exp(1j*t*theta)).real
        record = {u["model"]: u for u in ties if key(u) == key(row)}
        assert record.keys() == radii.keys()
        for model, radius in radii.items():
            u = record[model]
            close(radius, float(u["radius"]))
            close(radius, float(u["actual_norm"]))
            close(check[model](1), 0.)
            close(check[model](.99), float(u["S99_over_Y"]))
            close(check[model](1.01), float(u["S101_over_Y"]))
            close(float(u["tie_a_sse_over_Y"]), float(u["tie_b_sse_over_Y"]))
            assert S*check[model](.99) > 0 and S*check[model](1.01) < 0
    print("OK: 10 frozen comparisons, 39 finite ties, 1 unreachable phase tie.")


if __name__ == "__main__":
    main()
