"""Evaluate sealed material maps, blind waves, and true-current projection tails."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import campaign as run
import numpy as np
from scipy.linalg import eigh, qr, svd
from threadpoolctl import threadpool_limits

import backend_mechanisms as physics
import backend_tm as tm
from score_vector_cases import score, scoring_engine
from backend_fit import Clock, SPLIT_RANKS, fourier_basis, one_sided_rsvd, receiver_split
from backend_models import source_modules


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def relative(diff, ref):
    norm = np.linalg.norm(ref)
    return float(np.linalg.norm(diff) / norm) if norm > 1e-30 else None


def errors(diff, ref, support):
    return relative(diff, ref), relative(diff[support], ref[support])


def orthogonal(basis):
    if not basis.shape[1]:
        return basis
    q, r = qr(basis, mode="economic", check_finite=False)
    u, singular, _ = svd(r, full_matrices=False, check_finite=False)
    return q @ u[:, singular > singular[0] * 1e-9]


def defects(truth, basis, visible, origin, support):
    span = orthogonal(np.column_stack((visible, basis)))
    linear = truth - span @ (span.conj().T @ truth)
    span = orthogonal(basis)
    residual = truth - origin
    affine = residual - span @ (span.conj().T @ residual)
    values = (*errors(linear, truth, support), *errors(affine, truth, support))
    return values, linear, affine


def basis_record(out, stem, ending=""):
    return out / "current_basis" / f"{stem}_band0{ending}.npz"


def summary_fields(path, out, domain):
    online = read(path.with_suffix(".json"))
    paid = online.get("paid_candidate_s")
    clock_key = "wall_seconds" if domain.startswith("TM") else "wall_s"
    paid_record = next((point for point in online["history"]
                        if "objective" in point and point[clock_key] == paid), None)
    row = dict(domain=domain, mother=online["mother"], method=online["method"],
               observation=online["source_observation"], status=online["status"], stop=online["stop"],
               fit_wall_s=online["wall_s"], fit_cpu_s=online["cpu_s"],
               paid_candidate_s=paid, train_rms_sigma=online.get("training_rms_sigma"),
               train_objective=None if paid_record is None else paid_record["objective"],
               chosen_iteration=online.get("selected_iteration"), state_calls=online.get("state_calls"),
               source_artifact=str(path.relative_to(out)))
    return online, row


def store_truth(out, case, current, support, material):
    run.write_arrays(out / "current_scores" / f"{case}__truth.npz",
                     reference_current=current, support=support, reference_material=material)


def score_currents(row, online, out, stem, truth, support, solved, current_residual,
                   truth_residual, receiver, baseline):
    row["true_current_state_residual"] = float(truth_residual)
    row["candidate_state_residual"] = float(current_residual)
    row["candidate_current_full"], row["candidate_current_interior"] = errors(solved-truth, truth, support)
    detail = {"current_from_reconstruction": solved}
    selected = basis_record(out, stem)
    ended = basis_record(out, stem, "_terminal")
    if selected.is_file() or ended.is_file():
        later = load(ended if ended.is_file() else selected)
        terminal = defects(truth, later["basis"], later["visible"], later["origin"], support)[0]
        row.update(reached_rank=later["basis"].shape[1], available_cap_rank=later["basis"].shape[1],
                   cap_linear_tail_interior=terminal[1])
        stats = online["method_details"].get("basis", ())
        if stats:
            row.update(feedback_basis_ratio=stats[0]["feedback_on_basis_ratio"],
                       feedback_split_error=stats[0]["split_closure_relative"],
                       decoded_anchor_mismatch=stats[0]["decoded_mismatch"])
        if selected.is_file():
            item = load(selected)
            values, linear, affine = defects(truth, item["basis"], item["visible"], item["origin"], support)
            row.update(selected_rank=item["basis"].shape[1],
                       receiver_basis_leakage=relative(receiver @ item["basis"], receiver))
            _, row["aux_current_interior"] = errors(item["current"]-truth, truth, support)
            detail.update(linear_tail=linear, affine_tail=affine, auxiliary_current=item["current"])
        else:
            values = (None,) * 4
    elif baseline is not None:
        basis_for, visible, origin, used, reached, cap = baseline
        values, linear, affine = defects(truth, basis_for(used), visible, origin, support)
        terminal = defects(truth, basis_for(reached), visible, origin, support)[0] if reached != used else values
        limit = defects(truth, basis_for(cap), visible, origin, support)[0] if cap != reached else terminal
        row.update(selected_rank=orthogonal(basis_for(used)).shape[1], selected_rank_nominal=used,
                   reached_rank=orthogonal(basis_for(reached)).shape[1], available_cap_rank=cap,
                   cap_linear_tail_interior=limit[1])
        detail.update(linear_tail=linear, affine_tail=affine)
    else:
        values = terminal = (None,) * 4
    row.update(dict(zip(("linear_tail_full", "linear_tail_interior", "affine_tail_full", "affine_tail_interior"),
                        values, strict=True)))
    row.update(terminal_linear_tail_full=terminal[0], terminal_linear_tail_interior=terminal[1],
               terminal_affine_tail_interior=terminal[3])
    destination = out / "current_scores" / f"{stem}.npz"
    run.write_arrays(destination, **detail)
    row["current_artifact"] = str(destination.relative_to(out))


def vector_baseline(band, decoded, online, cache):
    method = online["method"]
    if method not in ("tsom", "fft_tsom", "shifted"):
        return None
    kind = "tsom" if method == "tsom" else "fft"
    cap = SPLIT_RANKS[-1]
    if kind not in cache:
        raw = one_sided_rsvd(band, cap, Clock(np.inf))[0] if kind == "tsom" else fourier_basis(band, cap)
        left, singular, visible = receiver_split(band.rx)
        origin = visible @ ((left.conj().T @ decoded) / singular[:, None])
        cache[kind] = raw - visible @ (visible.conj().T @ raw), visible, origin
    basis, visible, origin = cache[kind]
    audits = [r for r in online["history"] if r.get("basis") and "objective" in r]
    ranks = [(SPLIT_RANKS[min((r["iteration"]-1)//4, len(SPLIT_RANKS)-1)], r.get("selected")) for r in audits]
    used = next((rank for rank, chosen in reversed(ranks) if chosen), 0)
    reached = max((rank for rank, _ in ranks), default=0)
    return lambda rank: basis[:, :rank], visible, origin, used, reached, cap


def largest_pr_basis(out, stem):
    terminal = basis_record(out, stem, "_terminal")
    selected = basis_record(out, stem)
    path = terminal if terminal.is_file() else selected
    return load(path) if path.is_file() else None


def matched_vector_currents(records, out, band, decoded, truth, support, cache):
    runs = {read(path)["method"]: path for path in records}
    if "prsom" not in runs:
        return []
    prsom = largest_pr_basis(out, runs["prsom"].stem)
    if prsom is None:
        return []
    comparisons = []
    for method in ("tsom", "fft_tsom", "prsom_fourier"):
        if method not in runs:
            continue
        data = read(runs[method])
        if method == "prsom_fourier":
            other = largest_pr_basis(out, runs[method].stem)
            if other is None:
                continue
            max_rank = other["basis"].shape[1]
        else:
            provider, visible, origin, _, max_rank, _ = vector_baseline(band, decoded, data, cache)
        rank = min(prsom["basis"].shape[1], max_rank)
        if not rank:
            continue
        if method == "prsom_fourier":
            basis = other["basis"][:, :rank]
            visible, origin = other["visible"], other["origin"]
        else:
            basis = orthogonal(provider(rank))
        rank = basis.shape[1]
        left = defects(truth, prsom["basis"][:, :rank], prsom["visible"], prsom["origin"], support)[0]
        right = defects(truth, basis, visible, origin, support)[0]
        comparisons.append(dict(mother=data["mother"], control=method, shared_rank=rank,
                                prsom_linear_interior=left[1], comparison_linear_interior=right[1],
                                prsom_affine_interior=left[3], comparison_affine_interior=right[3]))
    return comparisons


def tm_baseline(block, decoded, online, cache):
    method = online["method"]
    if method not in ("tsom", "fft_tsom", "shifted"):
        return None
    from graft_solvers import deterministic_rank, PHASES
    from research.research_max_struct_r6.src.fft_tsom_ops import NativeFourierAPCS

    if "origin" not in cache:
        left, singular, vh = svd(block.S_rx, full_matrices=False, check_finite=False)
        rank, _ = deterministic_rank(singular)
        visible = vh[:rank].conj().T
        cache["origin"] = visible, visible @ ((left[:, :rank].conj().T @ decoded) / singular[:rank, None])
    visible, origin = cache["origin"]
    dimensions = [(2 * p[0])**2 for p in PHASES]
    cap = dimensions[-1]
    if method == "tsom":
        if "svd" not in cache:
            green = block.dense_G()
            _, leading = eigh(green.conj().T @ green,
                              subset_by_index=(len(green)-cap, len(green)-1), check_finite=False)
            leading = leading[:, ::-1].copy()
            cache["svd"] = leading - visible @ (visible.conj().T @ leading)
        def provider(rank):
            return cache["svd"][:, :rank]
    else:
        def provider(rank):
            if rank == 0:
                return np.empty((block.B.shape[0], 0), complex)
            if rank not in cache:
                corner = PHASES[dimensions.index(rank)][0]
                modes = NativeFourierAPCS(block.manifest.grid_shape, corner, visible)
                cache[rank] = modes.apply(np.eye(modes.k, dtype=complex))
            return cache[rank]
    phase = online["selected_phase"]
    used = dimensions[phase] if 0 <= phase < len(dimensions) else 0
    reached = max((p.get("L", 0) for p in online["phases"]), default=0)
    return provider, visible, origin, used, reached, cap


def score_vectors(out, args):
    source, scores = out / "vector_online", out / "vector_scores"
    scores.mkdir(parents=True, exist_ok=True)
    scoring_engine()
    rows, matched = [], []
    for family, cases, domain in (("te", run.TE_CASES, "TE"), ("pec", run.VECTOR_CASES, "3D PEC")):
        if args.families and family not in args.families:
            continue
        for case in cases:
            records = sorted(source.glob(f"{case}__*__*__full__*.json"))
            if not records:
                continue
            obs, band, _ = run.vector_rig(case)
            cache = {}
            physical, local = (physics.te_contrast(band, case) if family == "te"
                               else physics.pec_contrast(band, case))
            truth, residual, _ = physics.current_reference(band, physical, local)
            support = np.trace(local, axis1=1, axis2=2).real > .5 * band.components
            support = band.spatial_write(np.broadcast_to(support[:, None, None],
                                                         (band.spatial, band.components, 1))).ravel()
            store_truth(out, case, truth, support, local)
            decoded = obs.native_increment_band(0)
            for key in records:
                item = key.with_suffix(".npz")
                online, row = summary_fields(item, out, domain)
                measured = score(key, scores, tuple(args.te_grids), tuple(args.pec_grids), 51, True)
                if "metrics" in measured and item.is_file():
                    m = measured["metrics"]
                    row.update(material_l2=m["rel_l2"], inside_l2=m["inside_rel_l2"],
                               background_rms=m["outside_rms"], iou=m["iou"],
                               h1_sigma=m["H1"]["sigma"], h2_sigma=m["H2"]["sigma"],
                               h1_clean_sigma=m["H1"]["bias_sigma"], h2_clean_sigma=m["H2"]["bias_sigma"],
                               h1_refinement_sigma=m["H1"]["refinement_sigma"],
                               h2_refinement_sigma=m["H2"]["refinement_sigma"],
                               mesh_qualified=measured["refined_reference"],
                               both_waves_pass=measured["passes_both_wave_tests"],
                               holdout_artifact=str((scores / item.name).relative_to(out)))
                    candidate = load(item)["material"]
                    state = band.state(candidate)
                    solved = band.exact_current(candidate, state)
                    baseline = vector_baseline(band, decoded, online, cache)
                    score_currents(row, online, out, item.stem, truth, support, solved, state[2],
                                   residual, band.rx, baseline)
                rows.append(row)
                print(domain, case, online["method"], row.get("material_l2"), row.get("h1_sigma"),
                      row.get("h2_sigma"), flush=True)
            matched.extend(matched_vector_currents(records, out, band, decoded, truth, support, cache))
    if matched:
        run.write_json(out / "matched_vector_current_rank.json", matched)
    return rows


def score_tm(out, args):
    rows = []
    with tm.legacy_sources() as modules:
        mod = modules[0]
        for family, domain in (("classic", "TM Classic"), ("strong", "TM Strong")):
            if args.families and family not in args.families:
                continue
            source = out / "tm" / "online" / family
            methods = tuple(sorted({p.stem.rsplit("__", 1)[1] for p in source.glob("*.json")}))
            if not methods:
                continue
            tm.score_family(modules, family, SimpleNamespace(out=out / "tm", fronts=("oracle",), methods=methods,
                                                            mechanisms=False))
            truth_pack = mod.read_npz(tm.TM_DATA[family] / "offline_truth_and_circuit.npz")
            measured_rows = read(out / "tm" / "scores" / family / "metrics.json")
            train, oracle = run.tm_packet(mod, family, out)
            cache_by_case = {}
            for scored in measured_rows:
                name = scored["fit_id"]
                item = source / (name + ".npz")
                online, row = summary_fields(item, out, domain)
                if item.is_file() and "material_rel_l2" in scored:
                    k = online["scenario_index"]
                    if k not in cache_by_case:
                        _, block, _, _, _ = run.tm_rig(modules, train, oracle, k)
                        material = truth_pack["chi_coarse"][k].ravel()
                        mask = abs(material) >= mod.w2.SUPPORT_THRESHOLD
                        reference = block.state(material)
                        cache_by_case[k] = block, mask, reference, {}
                        store_truth(out, online["mother"], reference.J, mask, material)
                    block, mask, reference, cache = cache_by_case[k]
                    holdout = out / "tm" / "scores" / family / item.name
                    row.update(material_l2=scored["material_rel_l2"],
                               inside_l2=scored["material_inside_rel_l2"],
                               background_rms=scored["material_background_rms"], iou=scored["iou"],
                               h1_sigma=scored["h1_sigma"], h2_sigma=scored["h2_sigma"],
                               h1_clean_sigma=scored["h1_clean_sigma"], h2_clean_sigma=scored["h2_clean_sigma"],
                               holdout_artifact=str(holdout.relative_to(out)))
                    state = block.state(load(item)["chi"].ravel())
                    decoded = train["raw_target_fit"][k] - block.absolute_background
                    baseline = tm_baseline(block, decoded, online, cache)
                    score_currents(row, online, out, item.stem, reference.J, mask, state.J, state.relative_residual,
                                   reference.relative_residual, block.S_rx, baseline)
                rows.append(row)
                print(domain, online["mother"], online["method"], row.get("material_l2"),
                      row.get("h1_sigma"), row.get("h2_sigma"), flush=True)
        if (not args.families or "strong" in args.families) and not (out / "phase_audit/strong_tm_phase.json").is_file():
            from phase_audit import describe

            describe(out, modules)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=run.OUT)
    parser.add_argument("--families", nargs="+", choices=run.FAMILIES)
    parser.add_argument("--te-grids", nargs=2, type=int, default=(180, 240))
    parser.add_argument("--pec-grids", nargs=2, type=int, default=(24, 32))
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with source_modules("em"):
        from mac_memory_slot import reserve_mac_memory_slot
    reserve_mac_memory_slot("Port–Maxwell PR-SOM 独立真材料与盲波评估")
    with threadpool_limits(limits=1):
        rows = score_tm(out, args) + score_vectors(out, args)
    if not rows:
        raise SystemExit("No complete offline scores were generated")
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with (out / "paired_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    run.write_json(out / "paired_results.json", rows)


if __name__ == "__main__":
    main()
