"""Give checkable exact rank lower bounds for archived IEEE material and loading factors."""
import argparse
import csv
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".artifacts" / HERE.name
PRIMES = (65521, 65519)


def residue(matrix, prime):
    """Reduce every binary64 number exactly: x=m_integer*2**(exponent-53)."""
    matrix = np.asarray(matrix)
    if matrix.dtype != np.float64 or matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Require a finite two-dimensional binary64 array")
    mantissa, exponent = np.frexp(matrix)
    numer = np.ldexp(mantissa, 53).astype(np.int64)
    exponents, index = np.unique(exponent.astype(np.int64) - 53, return_inverse=True)
    powers = np.array([pow(2, int(e), prime) for e in exponents], dtype=np.int64)
    return (numer % prime) * powers[index.reshape(matrix.shape)] % prime


def pivot_minor(matrix, prime):
    """Select independent original rows and columns; return their ordered minor determinant."""
    a = matrix.copy()
    row_ids = np.arange(len(a))
    cols = []
    rank, determinant = 0, 1
    for j in range(a.shape[1]):
        hits = np.flatnonzero(a[rank:, j])
        if not hits.size:
            continue
        pivot = rank + int(hits[0])
        if pivot != rank:
            a[[rank, pivot]] = a[[pivot, rank]]
            row_ids[[rank, pivot]] = row_ids[[pivot, rank]]
        value = int(a[rank, j])
        determinant = determinant * value % prime
        multipliers = a[rank+1:, j] * pow(value, -1, prime) % prime
        a[rank+1:, j:] = (a[rank+1:, j:] - multipliers[:, None] * a[rank, j:]) % prime
        cols.append(j)
        rank += 1
        if rank == min(a.shape):
            break
    return row_ids[:rank].tolist(), cols, determinant


def determinant_mod(square, prime):
    """Replay the minor determinant with a separate forward elimination."""
    a = square.copy()
    sign, product = 1, 1
    for j in range(len(a)):
        k = next((k for k in range(j, len(a)) if a[k, j]), None)
        if k is None:
            return 0
        if k != j:
            a[[j, k]] = a[[k, j]]
            sign = -sign
        diagonal = int(a[j, j])
        product = product * diagonal % prime
        u = pow(diagonal, -1, prime)
        size = a.shape[0] - j - 1
        if size:
            scale = (a[j+1:, j] * u) % prime
            a[j+1:, j+1:] = (a[j+1:, j+1:] - scale.reshape(size, 1) * a[j, j+1:]) % prime
    return sign * product % prime


def certify(name, matrix):
    spectrum = np.linalg.svd(matrix, compute_uv=False)
    certificates = []
    for p in PRIMES:
        mod = residue(matrix, p)
        ix, jx, det = pivot_minor(mod, p)
        check = determinant_mod(mod[np.ix_(ix, jx)], p)
        if not det or check != det:
            raise ArithmeticError(f"Minor verification failed for {name}, p={p}")
        certificates.append({"prime": p, "rank_lower_bound": len(ix), "minor_determinant_mod_prime": det,
                             "minor_rows_zero_based": ix, "minor_columns_zero_based": jx})
    lower = max(c["rank_lower_bound"] for c in certificates)
    limit = min(matrix.shape)
    return {"factor": name, "shape": list(matrix.shape), "rank_lower_bound_exact_dyadic": lower,
            "rank_upper_bound_shape": limit, "rank_certified_dyadic": lower if lower == limit else None,
            "sigma_max": float(spectrum[0]), "sigma_min": float(spectrum[-1]),
            "relative_smallest": float(spectrum[-1]/spectrum[0]),
            "smallest_over_eps_dimension_sigma_max": float(spectrum[-1]/(np.finfo(float).eps*max(matrix.shape)*spectrum[0])),
            "certificates": certificates}


def self_test():
    for p in PRIMES:
        if any(p % d == 0 for d in range(2, int(p**.5) + 1)):
            raise ValueError("Modulus must be prime")
        a = np.array([[0., 2**-42, 1.], [1., -2.5, 0.], [0., 2**-41, 2.], [5., 0., 1.]])
        mod = residue(a, p)
        for (i, j), value in np.ndenumerate(a):
            n, d = value.as_integer_ratio()
            assert mod[i, j] == n * pow(d, -1, p) % p
        rows, cols, det = pivot_minor(mod, p)
        assert len(cols) == 3 and determinant_mod(mod[np.ix_(rows, cols)], p) == det
        repeated = np.vstack([a[0], a[0], 2*a[0]])
        assert len(pivot_minor(residue(repeated, p), p)[1]) == 1


def geometry_object_anchor(path):
    geometry, object_id, anchor, mode = path.stem.split("__")
    return geometry, object_id, anchor, mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", type=Path, default=OUT / "jacobian_nullspace")
    parser.add_argument("--output", type=Path, default=HERE / "evidence")
    args = parser.parse_args()
    self_test()
    paths = sorted(args.factors.glob("*__*__*__*.npz"))
    if len(paths) != 2 * 6 * 2 * 3:
        raise ValueError(f"Expected 72 archived B packets; found {len(paths)}")
    with (HERE / "evidence/jacobian_nullspace_decomp.csv").open(newline="") as handle:
        original = {(r["geometry"], r["object_id"], r["anchor"], r["mode"]): r for r in csv.DictReader(handle)}
    result, table = [], []
    max_projection_delta = 0.
    for path in paths:
        geometry, object_id, anchor, mode = geometry_object_anchor(path)
        with np.load(path, allow_pickle=False) as archive:
            jacobian = archive["J_real"]
            factor_name = "load_factor" if mode == "switch" else "J_real"
            factor = archive[factor_name]
            effective, finite_rank, n = map(int, archive["dimension_cutoffs"])
            vh = archive["right_singular_vectors"].T
            basis_defect = np.linalg.norm(vh @ vh.T - np.eye(n), ord=2)
            kernel = vh[finite_rank:]
            kernel_response = np.linalg.norm(jacobian @ kernel.T) / np.linalg.norm(jacobian)
            closure = None
            if mode == "switch":
                parent = path.with_name(path.name.replace("__switch.npz", "__full.npz"))
                with np.load(parent, allow_pickle=False) as full:
                    full_j = full["J_real"]
                    full_null = full["right_singular_vectors"][:, int(full["dimension_cutoffs"][1]):]
                closure = float(np.linalg.norm(factor @ full_j - jacobian)/np.linalg.norm(jacobian))
                if closure > 1e-12:
                    raise ArithmeticError(f"Broken physical loading factorization: {path}")
                # Equal kernels concern subspaces, not a column-by-column choice of basis.
                shared_kernel_distance = float(np.linalg.norm(kernel.T @ kernel - full_null @ full_null.T, ord=2))
            else:
                shared_kernel_distance = None
            energies = {}
            for label in ("truth", "error", "estimate"):
                x = archive[f"raw_material_{label}"]
                coefficients = vh @ x
                fractions = [float(z @ z / (x @ x))
                             for z in (coefficients[:effective], coefficients[effective:finite_rank], coefficients[finite_rank:])]
                if abs(sum(fractions)-1) > 1e-10:
                    raise ArithmeticError(f"Projection energy closure failed: {path}, {label}")
                energies[label] = fractions
        cert = certify(factor_name, factor)
        bound = 20 if mode == "static" else 156
        if (cert["rank_certified_dyadic"] != bound or finite_rank != bound or n != 216
                or basis_defect > 1e-10 or kernel_response > 1e-11):
            raise ArithmeticError(f"Physical rank or null-basis mismatch: {path}")
        source = original[geometry, object_id, anchor, mode]
        for label, fractions in energies.items():
            norm = float(source[f"{label}_squared_norm"])
            for subspace, independent in zip(("detectable", "weak", "null"), fractions):
                archived = float(source[f"{label}_{subspace}_energy"]) / norm
                max_projection_delta = max(max_projection_delta, abs(independent - archived))
        header = dict(geometry=geometry, object_id=object_id, anchor=anchor, mode=mode,
                      array_source=str(path.relative_to(ROOT)), factor_key=factor_name)
        result.append({**header, **cert})
        table.append({**header, "certified_rank_by_factorization": bound, "nullity": n-bound,
                      "effective_rank": effective, "factor_sigma_min": cert["sigma_min"],
                      "factor_smallest_over_eps_dim_sigma_max": cert["smallest_over_eps_dimension_sigma_max"],
                      "stored_null_basis_relative_response": float(kernel_response),
                      "right_basis_orthogonal_defect": float(basis_defect), "loading_relative_closure": closure,
                      "switched_vs_full_kernel_projector_distance": shared_kernel_distance,
                      **{f"{k}_{s}_fraction_of_own_energy": e for k, fractions in energies.items()
                         for s, e in zip(("effective", "weak", "null"), fractions)}})
    if max_projection_delta > 1e-10:
        raise ArithmeticError(f"Projection discrepancy against the original table: {max_projection_delta}")
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = {
        "objects": 6, "conditions": len(result), "primes": PRIMES,
        "maximum_projection_fraction_difference_vs_csv": max_projection_delta,
        "contract": "Each determinant is for the indicated ordered minor of the exact dyadic binary64 source array. "
                    "Full rows and fixed rows attain their shape bounds. Switching uses a certified full-column "
                    "real network loading factor, the separately certified full-port differential, and physical "
                    "Schur composition. The directly rounded switched product need not share algebraic rank.",
        "rank_certificates": result}
    (args.output / "astra_dyadic_minors.json").write_text(json.dumps(receipt, separators=(",", ":"))+"\n")
    with (args.output / "astra_factor_projection.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(f"{len(result)} factors, {len(result)*len(PRIMES)} verified minor determinants")


if __name__ == "__main__":
    main()
