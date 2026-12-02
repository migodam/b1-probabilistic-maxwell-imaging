"""Fourier-seed defects, affine representation and real material Schur audits."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy import linalg

from routeb_operators import (
    HERE, CompatibleResponse, Disk, ExactResponse, HelmholtzResponse, adjoint_error,
    build_basis, dominant, fourier, norm, readout, receivers, relative, remove, timed,
)
from routeb_data import load_diagnostic

CFG = json.loads((HERE / "FROZEN_DIAGNOSTIC.json").read_text())


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def _adjoint(forward, x, y):
    return adjoint_error(forward, lambda f: forward(f, adjoint=True), x, y)


def operator_layer(offline, out):
    begin, cpu = perf_counter(), process_time()
    case = offline.case
    truth = np.asarray(offline.material_reference, np.float64).reshape(-1)
    early = offline.early_material.reshape(-1)
    counts = Counter()
    disk = Disk(case, counts)
    seed = fourier(case.side, CFG["fourier_seed_count"])
    adj_seed = fourier(case.side, seed.shape[1], start=17)
    true_inverse = ExactResponse(disk, truth)
    ref_response = true_inverse.apply(seed)
    result = []
    configs = [("pde9", 4, gamma, 0) for gamma in CFG["loss_times_roi"]]
    configs.extend((("pde5", 2, 1., 0), ("local4", 4, 1., CFG["local_jacobi_steps"])))
    result.append(dict(arm="exact", gamma_times_L=None, reference="oracle",
                       seed_defect=relative(seed-disk.action(ref_response, truth), seed),
                       adjoint_error=_adjoint(true_inverse.apply, seed, adj_seed),
                       response_error=0., response_gain=norm(ref_response)/norm(seed),
                       factor_bytes=true_inverse.storage_bytes))
    base = None
    for arm, order, damping, local in configs:
        response = HelmholtzResponse(case, truth, counts, order=order, loss=damping, local=local)
        p = response.apply(seed)
        residual = seed-disk.action(p, truth)
        row = dict(arm=arm, gamma_times_L=damping, reference="oracle",
                   seed_defect=relative(residual, seed), response_error=relative(p-ref_response, ref_response),
                   adjoint_error=_adjoint(response.apply, seed, adj_seed),
                   response_gain=norm(p)/norm(seed), factor_bytes=response.storage_bytes)
        if local:
            mul = response.multiply_form(seed)
            row.update(mul_defect=relative(seed-disk.action(mul, truth), seed),
                       id_vs_mul=relative(p-mul, seed))
        if arm == "pde9" and damping == 0.:
            base = response
            untreated = p
        if arm == "pde9" and damping != 0.:
            delta_l_p = (response.operator-base.operator) @ base.inverse(seed)
            predicted = response.q*truth[:, None]*response.inverse(delta_l_p)
            row.update(loss_identity=relative((p-untreated)-predicted, ref_response),
                       response_change_vs_loss0=relative(p-untreated, untreated))
        result.append(row)
    frozen = HelmholtzResponse(case, early, counts)
    p = frozen.apply(seed)
    d = seed-disk.action(p, truth)
    delta_material = (truth-early)[:, None]
    physical_g = disk.green(p)
    approx_g = -frozen.q*frozen.inverse(seed)
    material_part = delta_material*physical_g
    green_part = early[:, None]*(physical_g-approx_g)
    material_alt = delta_material*approx_g
    green_alt = truth[:, None]*(physical_g-approx_g)
    row = dict(arm="pde9", gamma_times_L=1., reference="early",
               seed_defect=relative(d, seed), response_error=relative(p-ref_response, ref_response),
               adjoint_error=_adjoint(frozen.apply, seed, adj_seed),
               response_gain=norm(p)/norm(seed), factor_bytes=frozen.storage_bytes,
               drift_state=relative(material_part, seed), drift_green=relative(green_part, seed),
               drift_cross=float(2*np.vdot(material_part, green_part).real/norm(seed)**2),
               drift_identity=relative(d-material_part-green_part, seed),
               drift_identity_alt=relative(d-material_alt-green_alt, seed))
    result.append(row)
    write_json(out, dict(case=case.id, shape=case.shape, kL=case.kL, early_paid=offline.early.paid_wall_s,
                         rows=result, counters=dict(counts), paid_wall_s=perf_counter()-begin,
                         paid_cpu_s=process_time()-cpu))


def physical_packet(disk, case, m, known, fbank, groups, rank=48):
    """Paid fixed-material auxiliary replay, using only fit observations."""
    e = case.B+disk.green(known)
    j = known.copy()
    beta = CFG["operator_beta"]
    w = 1./(1.+beta*m[:, None])
    data_scale = np.maximum(np.linalg.norm(case.Y, axis=0), 1e-12)
    state_scale = np.maximum(np.linalg.norm(case.B, axis=0), 1e-12)
    basis = [build_basis(g, fbank, rank, min(24,rank), disk.counts).dark for g in groups]
    for _ in range(12):
        rd = np.where(case.mask, case.S@j-case.Y, 0.)
        rs = w*w*(j-m[:, None]*e)/state_scale**2
        gradient = case.S.conj().T@(rd/data_scale**2)+rs-disk.green(m[:, None]*rs, adjoint=True)
        source_dir = np.zeros_like(j)
        for g, u in zip(groups, basis):
            source_dir[:, g.columns] = -u@(u.conj().T@gradient[:, g.columns])
        gd = disk.green(source_dir)
        sd = np.where(case.mask, case.S@source_dir, 0.)/data_scale
        ad = w*(source_dir-m[:, None]*gd)/state_scale
        den = (abs(sd)**2).sum(axis=0)+(abs(ad)**2).sum(axis=0)
        num = -(gradient.conj()*source_dir).real.sum(axis=0)
        alpha = np.divide(num, den, out=np.zeros_like(den), where=den>0)
        j += source_dir*alpha
        e += gd*alpha
    return j


def source_packets(kind, bank, protected, disk, groups, snapshots, case):
    if kind == "low":
        return [(bank[:, :protected],)*len(groups)]
    if kind == "annulus":
        return [(bank[:, protected:protected+CFG["fourier_seed_count"]],)*len(groups)]
    m, j = snapshots
    e = case.B+disk.green(j)
    residual = m[:, None]*e-j
    out = []
    for group in groups:
        subset = group.columns
        seed = residual[:, subset]
        if kind != "residual_full":
            seed = group.project(seed)
        scale = norm(m[:, None]*e[:, subset])+norm(j[:, subset])
        chosen, _, _ = dominant(seed, CFG["fourier_seed_count"], scale, disk.counts)
        out.append(chosen)
    return [tuple(out)]


def _material_errors(m, truth, columns):
    peak = np.max(truth)
    interior = truth > .1*peak
    target = truth > .5*peak
    estimated = m > .5*peak
    energy = np.linalg.norm(columns, axis=1)
    dark = energy <= np.quantile(energy, .1)
    diff = m-truth
    return dict(material_total_nrmse=relative(diff, truth),
                material_interior_nrmse=relative(diff[interior], truth[interior]),
                dark_pixel_error_rms=float(np.linalg.norm(diff[dark])/np.sqrt(dark.sum())),
                iou=float(np.count_nonzero(target & estimated)/max(1, np.count_nonzero(target | estimated))))


def _probe(count, n):
    # Interpret the spectrum as Ritz values in a common, fixed real material space.
    rng = np.random.default_rng(20261202)
    return np.linalg.qr(rng.normal(size=(n, count)), mode="reduced")[0]


def _schur(disk, u, au, g, e, m, probe, case):
    w = 1./(1.+CFG["operator_beta"]*m)
    ynorm = np.maximum(np.linalg.norm(case.Y[:, g.columns], axis=0), 1e-12)
    bnorm = np.maximum(np.linalg.norm(case.B[:, g.columns], axis=0), 1e-12)
    result = np.zeros((probe.shape[1], probe.shape[1]))
    for local, s in enumerate(g.columns):
        design = np.vstack((g.s@u/ynorm[local], w[:, None]*au/bnorm[local]))
        q, _, _ = dominant(design, u.shape[1], 1., disk.counts)
        target = (w*e[:, s]/bnorm[local])[:, None]*probe
        removed = q[-len(m):].conj().T@target
        result += (target.conj().T@target-removed.conj().T@removed).real
    return result


def measure(disk, groups, bases, m, jtrue, janchor, case, *, soft=False, probe=None):
    beta = CFG["operator_beta"]
    w = 1./(1.+beta*m[:, None])
    eeu, eew = janchor.copy(), janchor.copy()
    jerr = jtrue-janchor
    ae = disk.action(jerr, m)
    e_true = case.B+disk.green(jtrue) if probe is not None else None
    schur = None if probe is None else np.zeros((probe.shape[1], probe.shape[1]))
    for receiver, basis in zip(groups, bases):
        u = basis.full(receiver, soft)
        ii = receiver.columns
        eeu[:, ii] += u @ (u.conj().T @ jerr[:, ii])
        au = disk.action(u, m)
        coefficients = linalg.lstsq(w*au, w*ae[:, ii], cond=1e-12, check_finite=False,
                                    lapack_driver="gelsy")[0]
        eew[:, ii] += u @ coefficients
        if probe is not None:
            schur += _schur(disk, u, au, receiver, e_true, m, probe, case)
    results = []
    for label, current in (("euclidean", eeu), ("state_weighted", eew)):
        err = current-jtrue
        ge = disk.green(err)
        state = err-m[:, None]*ge
        field = case.B+disk.green(current)
        material = readout(current, field, beta, case.lower, case.upper, case.initial)
        plain = readout(current, field, 0., case.lower, case.upper, case.initial)
        results.append(dict(projection=label, relative_current=relative(err, jtrue),
                            relative_field=relative(ge, disk.green(jtrue)), relative_state=relative(state, m[:, None]*case.B),
                            relative_cie_state=relative(w*state, w*m[:, None]*case.B),
                            **_material_errors(material, m, field+beta*current),
                            ordinary_readout_total=relative(plain-m, m),
                            hard_visible_error_max=max(norm(g.visible.conj().T@(current[:, g.columns]-janchor[:, g.columns]))
                                                       for g in groups)))
    return results, schur


def angle(left, right):
    return float(min(1., norm(linalg.svdvals(remove(left, right))[:1])))


def actual_anchors(offline, disk, start, bank, groups, early_rank=None):
    if offline.early_current is not None and early_rank is None:
        early = offline.early_current
    else:
        early = physical_packet(disk, offline.case, offline.early_material, start, bank, groups,
                                rank=48 if early_rank is None else early_rank)
    out = {"early": early, "cold": start}
    for name, detail in (("warm", offline.warm), ("warm2", getattr(offline, "warm_2lambda", None))):
        if detail is not None:
            m = detail.material.reshape(-1)
            e = ExactResponse(disk, m).apply(m[:, None]*offline.case.B)
            mapped = start.copy()
            for g in groups:
                mapped[:, g.columns] += g.project(e[:, g.columns])
            out[name] = mapped
    return out


def space_layer(offline, out, kind, *, protected_anchor=False):
    begin, cpu = perf_counter(), process_time()
    case = offline.case
    m = np.asarray(offline.material_reference, np.float64).reshape(-1)
    counts = Counter()
    disk = Disk(case, counts)
    groups, jd = receivers(case, CFG["receiver_rank"], counts)
    rank_bank = fourier(case.side, 144)
    trial_m = dict(oracle=m, early=offline.early_material)
    for name, value in (("warm", offline.warm), ("warm2", getattr(offline, "warm_2lambda", None))):
        if value is not None:
            trial_m[name] = value.material.reshape(-1)
    true_inverse = ExactResponse(disk, m)
    jtrue = true_inverse.apply(m[:, None]*case.B)
    references = dict(oracle=(true_inverse, HelmholtzResponse(case, m, counts)))
    for key, value in trial_m.items():
        if key != "oracle":
            references[key] = ExactResponse(disk, value), HelmholtzResponse(case, value, counts)
    anchors = actual_anchors(offline, disk, jd, rank_bank, groups,
                             early_rank=CFG["stage2_primary_rank"][1] if protected_anchor else None)
    schur_probe = _probe(40, case.n)
    saved, rows, spectra = {}, [], []
    jd_floor = np.sqrt(sum(norm(g.visible.conj().T@(jtrue[:,g.columns]-jd[:,g.columns]))**2 for g in groups))
    field_state_error = relative(disk.action(jtrue, m)-m[:, None]*case.B, m[:, None]*case.B)
    ranks = [CFG["stage2_primary_rank"]] if protected_anchor else CFG["rank_and_protected_rank"]
    for rank, protected in ranks:
        primary = [rank, protected] == CFG["stage2_primary_rank"]
        for reference, (rinv, pde) in references.items():
            ref = trial_m[reference]
            akey = reference if reference in {"warm", "warm2"} else ("early" if kind.startswith("residual") else "cold")
            janchor = anchors[akey]
            # Oracle inverse acts on the same early packet, never on true residual in the main R2 table.
            seed_m = trial_m["early"] if reference=="oracle" else ref
            seed_anchor = anchors["early"] if reference=="oracle" else janchor
            allocations, = source_packets(kind, rank_bank, protected, disk, groups,
                                            (seed_m, seed_anchor), case)
            compatible = [CompatibleResponse(pde.apply, g, ref, CFG["operator_beta"], counts) for g in groups]
            local = HelmholtzResponse(case, ref, counts, local=CFG["local_jacobi_steps"])
            arms = ("fourier", "exact", "pde9", "TQ", "local4", "raw_seed", "diag_seed")
            if kind.startswith("residual"):
                arms += ("physical_exact_seed",)
            pure = [build_basis(g, rank_bank, rank, protected, counts) for g in groups]
            for arm in arms:
                timer = perf_counter()
                bases, commutators, novel_fractions, compatible_gains = [], [], [], []
                for group, seed, comp, control in zip(groups, allocations, compatible, pure):
                    if arm == "fourier":
                        chosen = control
                    else:
                        responses = {
                            "exact": rinv.apply, "pde9": pde.apply, "TQ": comp, "local4": local.apply,
                            "raw_seed": lambda x: x, "diag_seed": lambda x: ref[:, None]*x,
                            "physical_exact_seed": lambda x: rinv.apply(x),
                        }
                        inp = seed
                        if arm == "physical_exact_seed":
                            s = group.columns
                            e = case.B[:, s]+disk.green(janchor[:, s])
                            inp = ref[:, None]*e-janchor[:, s]
                        raw = responses[arm](inp) if inp.shape[1] else inp
                        chosen = build_basis(group, rank_bank, rank, protected, counts,
                                             response=responses[arm], raw=raw, seed=inp)
                        if arm in ("exact", "pde9", "TQ") and inp.shape[1]:
                            p = responses[arm](inp)
                            delta = disk.action(group.project(p), ref)-group.project(disk.action(p, ref))
                            commutators.append(relative(delta, inp))
                            dloc, _, _ = dominant(np.column_stack((control.dark[:, :protected], group.project(inp),
                                                            group.project(ref[:,None]*inp))), 3*inp.shape[1]+protected, 1., counts)
                            r = group.project(p)
                            novel_fractions.append(relative(remove(dloc, r), r))
                            if arm=="TQ":
                                weight = 1./(1.+CFG["operator_beta"]*ref[:, None])
                                aux = lambda x: x+pde.q*ref[:,None]*linalg_aux(pde, x)
                                compatible_gains.append(relative(weight*(aux(p)-inp), weight*inp) -
                                                        relative(weight*(aux(group.project(pde.apply(inp)))-inp), weight*inp))
                    bases.append(chosen)
                setup_elapsed = perf_counter()-timer
                probe = schur_probe if primary and arm in ("fourier", "exact", "pde9", "TQ", "local4") else None
                for soft in ((False, True) if primary else (False,)):
                    scores, schur = measure(disk, groups, bases, m, jtrue, janchor, case, soft=soft, probe=probe)
                    prefix = dict(case=case.id, reference=reference, aff_anchor=akey, arm=arm, seed=kind, rank=rank,
                                  protected=protected, soft=soft, visible_ranks=[g.visible.shape[1] for g in groups],
                                  seed_ranks=[s.shape[1] for s in allocations], achieved=[b.dark.shape[1] for b in bases],
                                  added_response=[b.response for b in bases], fallback=[b.fallback for b in bases],
                                  positive_sv_min=min((b.singular[b.response-1] for b in bases if b.response), default=None),
                                  angle_to_fourier_max=max(angle(c.dark, b.dark) for c, b in zip(pure, bases)),
                                  orthogonality_max=max(norm(b.dark.conj().T@b.dark-np.eye(rank)) for b in bases),
                                  source_lock_max=max(norm(g.visible.conj().T@b.dark) for g,b in zip(groups,bases)),
                                  commutator_mean=float(np.mean(commutators)) if commutators else None,
                                  unique_propagation_mean=float(np.mean(novel_fractions)) if novel_fractions else None,
                                  TQ_aux_state_gain_mean=float(np.mean(compatible_gains)) if compatible_gains else None,
                                  basis_build_wall_s=setup_elapsed)
                    for result in scores:
                        rows.append(prefix | result)
                    if primary and not soft:
                        map_key = f"{reference}__{arm}__{rank}_{protected}"
                        saved[map_key+"__innovation_sv"] = bases[0].singular
                        if schur is not None:
                            saved[map_key+"__schur_matrix"] = schur
                            saved[map_key+"__schur_eigenvalues"] = linalg.eigvalsh(schur, check_finite=False)
                    if schur is not None:
                        sp = linalg.eigvalsh(schur, check_finite=False)
                        spectra.append(prefix | dict(ritz_min=float(sp[0]), ritz_median=float(np.median(sp)),
                                                     ritz_max=float(sp[-1]), ritz_trace=float(sp.sum()), ritz_size=len(sp)))
            if primary:
                saved[reference+"__anchor"] = janchor
    np.savez_compressed(out.with_suffix(".npz"), **saved)
    write_json(out, dict(case=case.id, shape=case.shape, kL=case.kL, seed=kind,
                         early_anchor_construction_rank=24 if protected_anchor else 48,
                         jd_euclidean_floor=jd_floor/norm(jtrue), normalized_truth_state_residual=field_state_error,
                         paid_early_wall_s=offline.early.paid_wall_s, rows=rows, schur=spectra, counters=dict(counts),
                         paid_wall_s=perf_counter()-begin, paid_cpu_s=process_time()-cpu))


def linalg_aux(response, value):
    # B0 is used only in the offline auxiliary-constrained identity check.
    if not hasattr(response, "background_factor"):
        from scipy.sparse.linalg import splu
        with timed(response.counts, "auxiliary_green_LU"):
            response.background_factor = splu(response.background)
        response.counts["auxiliary_green_LU_count"] += 1
    response.counts["auxiliary_green_RHS"] += value.shape[1]
    with timed(response.counts, "auxiliary_green_solve"):
        return response.background_factor.solve(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", type=int, choices=[1, 2], required=True)
    parser.add_argument("--seed", choices=["low", "annulus", "residual", "residual_full"], default="low")
    parser.add_argument("--protected-anchor", action="store_true",
                        help="Offline matched replay with the early dark anchor itself in the protected planes.")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--out", type=Path, default=HERE/"development")
    args = parser.parse_args()
    if args.protected_anchor and not (args.layer==2 and args.seed.startswith("residual")):
        parser.error("The common protected anchor is a residual representation control.")
    cases = args.cases or CFG[f"layer{args.layer}_cases"]
    folder = args.out / (f"layer{args.layer}" if args.layer==1 else
                         ("layer2_protected_" if args.protected_anchor else "layer2_")+args.seed)
    folder.mkdir(parents=True, exist_ok=True)
    for case_id in cases:
        out = folder / f"{case_id}.json"
        if out.is_file():
            continue
        print("BEGIN", case_id, args.layer, args.seed, flush=True)
        data = load_diagnostic(case_id)
        if args.layer == 1:
            operator_layer(data, out)
        else:
            space_layer(data, out, args.seed, protected_anchor=args.protected_anchor)
        print("PAID", out, flush=True)


if __name__ == "__main__":
    main()
