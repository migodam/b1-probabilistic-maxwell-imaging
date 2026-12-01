"""Audit signed-update paths and matched costs without reading truth or held-out data."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from online import COST_COLUMNS, METHODS, TM_SOURCE, Settings, damped_direction, make_host_basis

CLASSICS = ("born", "tsom", "csi", "cie_hard", "cie_soft", "dbim")


def algebra():
    rng = np.random.default_rng(32029)
    host = rng.normal(size=(23, 5))
    weak = rng.normal(size=(23, 31))
    residual = rng.normal(size=23)
    damping = 0.75
    ridge = make_host_basis(host, "ridge", rtol=0.0, atol=0.0, host_damping=damping)
    joint = damped_direction(np.c_[host, weak], residual, damping)[host.shape[1]:]
    profiled = damped_direction(ridge.apply(weak), ridge.apply(residual), damping)
    relative = float(np.linalg.norm(joint - profiled) / np.linalg.norm(joint))
    if relative > 1e-12:
        raise ArithmeticError(f"Damped Schur and joint GN weak steps differ: {relative}")
    hard = make_host_basis(host, "hard", rtol=0.0, atol=0.0, host_damping=damping)
    idempotence = float(np.linalg.norm(hard.apply(hard.apply(weak)) - hard.apply(weak)))
    annihilation = float(np.linalg.norm(hard.apply(host)) / np.linalg.norm(host))
    if max(idempotence, annihilation) > 1e-12 or hard.rank != host.shape[1]:
        raise ArithmeticError("Hard projector failed orthogonality or host annihilation")
    return dict(schur_weak_relative_error=relative, hard_idempotence_absolute_error=idempotence,
                full_host_relative_retention=annihilation, hard_rank=hard.rank)


def cpu_path(archive, report):
    return archive["cpu_seconds"] + report["model_setup_cpu_s"]


def audit_run(archive, method, warm_reference):
    settings = Settings()
    chi = archive["chi"]
    phase = archive["phase"]
    decision = archive["decision"]
    actual = archive["accepted_update"]
    proposal = archive["proposed_update"]
    masks = archive["update_mask"]
    objective = archive["native_objective"]
    offset = settings.warm_steps
    fields = archive["diagnostic_columns"].tolist()
    diagnostics = dict(zip(fields, archive["diagnostics"].T))
    np.testing.assert_allclose(warm_reference, chi[:offset + 1], rtol=0.0, atol=2e-12)
    np.testing.assert_array_equal(archive["pre_chi"], chi[:-1])
    np.testing.assert_array_equal(actual, np.diff(chi, axis=0))
    np.testing.assert_array_equal(archive["pre_white_residual"], archive["white_residual"][:-1])
    np.testing.assert_array_equal(archive["cost_columns"], COST_COLUMNS)
    if not np.isfinite(archive["pre_white_gradient"][decision == "accepted"]).all():
        raise ArithmeticError(f"{method}: accepted step lacks its exact pre-step gradient")
    if np.any(np.diff(objective[offset:]) > 1e-8):
        raise ArithmeticError(f"{method}: original-wave merit increased")
    if np.any(np.diff(archive["cost"], axis=0) < 0) or np.any(np.diff(archive["cpu_seconds"]) < 0):
        raise ArithmeticError(f"{method}: nonmonotone work counter")
    if np.any(chi < 0.0) or np.any(chi > settings.chi_upper):
        raise ArithmeticError(f"{method}: contrast left the frozen box")
    if np.any(actual[offset:][~masks[offset:]]) or np.any(proposal[offset:][~masks[offset:]]):
        raise ArithmeticError(f"{method}: step applied outside its current update support")

    limit = np.where(phase == "weak", settings.weak_limit, settings.host_limit)
    if np.any(np.max(np.abs(actual[offset:]), axis=1) > limit[offset:] + 1e-13):
        raise ArithmeticError(f"{method}: trust radius violated")
    if np.any(actual[offset:][decision[offset:] != "accepted"]):
        raise ArithmeticError(f"{method}: rejecting a candidate changed the material")
    selected = decision == "accepted"
    np.testing.assert_allclose(diagnostics["original_actual_gain"][selected], -np.diff(objective)[selected],
                               rtol=1e-9, atol=1e-9)
    if np.any(diagnostics["original_gain_ratio"][selected] + 1e-13 < settings.minimum_gain_ratio):
        raise ArithmeticError(f"{method}: accepted linear/nonlinear gain ratio was too small")
    if np.any((phase == "weak") & selected &
              (diagnostics["template_alignment_z"] < settings.minimum_template_z)):
        raise ArithmeticError(f"{method}: accepted weak step below the training score floor")
    if method != "host_projected" and np.any(diagnostics["projection_rank"][np.isfinite(
            diagnostics["projection_rank"])]):
        raise ArithmeticError(f"{method}: identity control used a nonidentity projector")
    if method == "joint_gn" and np.any(phase[offset:] != "joint"):
        raise ArithmeticError("Joint GN did not follow the joint-only schedule")
    return dict(
        phases=dict(Counter(phase)),
        decisions=dict(Counter(decision)),
        accepted_weak=int(np.sum(selected & (phase == "weak"))),
        accepted_host=int(np.sum(selected & (phase == "host"))),
        cauchy_fallback_count=int(np.nansum(diagnostics["cauchy_fallback"])),
        maximum_projector_orthogonality_error=float(np.nanmax(
            diagnostics["projector_orthogonality_error"], initial=0.0)),
    )


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(root):
    runs, public = root / "runs", root / "data" / "public"
    observations = sorted(pack.stem for pack in public.glob("*.npz"))
    if len(observations) != 16:
        raise ValueError(f"Expected 16 public packs, found {len(observations)}")
    manifest = json.loads((root / "data" / "manifest.json").read_text())
    inherited = {row["id"] for row in manifest["observations"] if row["role"] == "inherited"}
    summary = {}
    for observation in observations:
        pack = f"{observation}.npz"
        input_digest = sha256(public / pack)
        if observation in inherited and sha256(TM_SOURCE / "data" / "public" / pack) != input_digest:
            raise ArithmeticError(f"Public training copy changed for {observation}")
        with np.load(runs / f"{observation}__dbim.npz", allow_pickle=False) as archive:
            meta = json.loads(str(archive["run_metadata"]))
            budget = float(cpu_path(archive, meta)[-1])
        with np.load(runs / f"{observation}__cie_hard.npz", allow_pickle=False) as archive:
            warm_reference = archive["chi"][:Settings().warm_steps + 1]
        methods = {}
        for method in (*METHODS, *CLASSICS):
            with np.load(runs / f"{observation}__{method}.npz", allow_pickle=False) as archive:
                meta = json.loads(str(archive["run_metadata"]))
                expected = 1 if method == "born" else 200
                if meta["steps"] != expected or archive["chi"].shape != (expected + 1, 1024):
                    raise ArithmeticError(f"Incomplete {observation} {method} run")
                times = cpu_path(archive, meta)
                affordable = np.flatnonzero(times <= budget)
                row = dict(matched_cpu_step=int(affordable[-1]) if affordable.size else None,
                           paid_final_cpu_s=float(times[-1]))
                if method in METHODS:
                    if meta["input_sha256"] != input_digest:
                        raise ArithmeticError(f"{observation} {method} used a different public pack")
                    row.update(audit_run(archive, method, warm_reference))
                methods[method] = row
        summary[observation] = dict(dbim_cpu_budget_s=budget, input_sha256=input_digest, methods=methods)
    return dict(algebra=algebra(), observations=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Audited {len(result['observations'])} observations in {args.output}")
