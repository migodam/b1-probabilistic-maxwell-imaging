"""Audit coarse reference fields and ports at actual sealed hopping checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from audit_frequency_phase import ARMS, load_sealed_materials, predict
from large_data import _atomic_json, _atomic_npz, _json_ready, load_offline, load_online
from score_a import relative, score_material


TERMS = ("auxiliary_minus_original", "material_motion_from_warm", "warm_minus_coarse_truth",
         "coarse_truth_minus_fine_truth", "fine_truth_minus_noisy")


def measure_ports(online, truth, reuse_coarse=None):
    train = np.ix_(np.searchsorted(truth.high.master_rx_index, online.rx_index),
                   np.searchsorted(truth.high.master_tx_index, online.tx_index))
    fine_clean, fine_noisy = truth.high.clean[train], truth.high.noisy[train]
    if not np.array_equal(online.Y, fine_noisy):
        raise ValueError("The offline and online observations do not share the same noisy ports")
    held_clean, _ = truth.high.holdout_for(online.rx_index)
    if reuse_coarse is None:
        sources = np.r_[online.tx_angles, truth.high.heldout_angles]
        coarse, proof = predict(truth.material, truth.side, online.electrical, sources, online.rx_angles)
        coarse_train, coarse_held = coarse[:, :online.nt], coarse[:, online.nt:]
    else:
        record = json.loads((reuse_coarse/"PORT_COMPONENTS.json").read_text(encoding="utf-8"))
        proof = record["coarse_truth_audit"]
        if ((record["case_id"], record["side"], record["electrical"]) != (truth.id, truth.side, online.electrical)
                or not 0. <= proof["max_residual"] <= 1.e-8):
            raise ValueError("The saved coarse reference lacks qualification for this case and grid")
        expected = dict(train_mask=online.mask, train_tx=online.tx_index, rx=online.rx_index,
                        held_tx=truth.high.heldout_index, fine_clean_train=fine_clean,
                        noisy_train=online.Y, fine_clean_held=held_clean)
        with np.load(reuse_coarse/"PORT_COMPONENTS.npz", allow_pickle=False) as arrays:
            if not all(np.array_equal(value, arrays[key]) for key, value in expected.items()):
                raise ValueError("The saved coarse reference used different observations or ports")
            coarse_train, coarse_held = arrays["coarse_train"], arrays["coarse_held"]
        for field, reference in ((coarse_train, fine_clean), (coarse_held, held_clean)):
            if field.shape != reference.shape or not np.isfinite(field).all():
                raise ValueError("The saved coarse fields are incomplete")
    return coarse_train, fine_clean, coarse_held, held_clean, proof


def closed_checkpoints(directory, arm):
    proof = json.loads((directory/f"{arm}.json").read_text(encoding="utf-8"))
    events = {r["array_index"]: r for r in proof["events"] if "array_index" in r and r["qualified"]}
    warm, = (i for i, event in events.items() if event["stage"] == "shared_paid_warm")
    selected = proof["chosen"]["array_index"]
    depths = {r["stage"].removesuffix("_exit"): r["optical_depth"]
              for r in proof["events"] if "optical_depth" in r}
    with np.load(directory/f"{arm}.npz", allow_pickle=False) as archive:
        ports = archive["predicted"]
        auxiliary = (
            dict(zip(archive["auxiliary_index"], archive["auxiliary_ports"], strict=True))
            if "auxiliary_index" in archive.files else {}
        )
    if not set(auxiliary).issubset(events) or any(events[i]["stage"] not in depths for i in auxiliary):
        raise ValueError(f"Auxiliary ports in {arm} did not match a paid CIE checkpoint")
    return ports, auxiliary, events, depths, warm, selected


def decompose(arms, band, coarse, clean):
    arrays, summaries = {}, {}
    observed = band.Y[band.mask]
    energy = float(np.vdot(observed, observed).real)
    if energy <= 0.:
        raise ValueError("Measured fields must have positive energy")

    for arm, (ports, auxiliary, events, depths, warm, selected) in arms.items():
        rows, components = [], []
        for index in sorted({warm, selected, *auxiliary}):
            original = ports[index]
            stored_auxiliary = index in auxiliary
            current_ports = auxiliary.get(index, original)
            terms = np.stack((current_ports-original, original-ports[warm], ports[warm]-coarse,
                              coarse-clean, clean-band.Y))[:, band.mask]
            error = current_ports[band.mask]-observed
            closure = float(np.linalg.norm(terms.sum(axis=0)-error)/np.sqrt(energy))
            if closure > 1.e-12:
                raise RuntimeError(f"Complex port terms do not close for {arm} checkpoint {index}")
            gram = (terms.conj() @ terms.T).real/energy
            squared = float(np.vdot(error, error).real/energy)
            event = events[index]
            rows.append(dict(array_index=index, stage=event["stage"], updates=event["updates"],
                             paid_wall_s=event["paid_wall"], auxiliary_current_measured=stored_auxiliary,
                             material_selected=index == selected, optical_depth=depths.get(event["stage"]),
                             normalized_gram=gram, normalized_term_norms=np.sqrt(np.diag(gram)),
                             normalized_total=squared**.5, max_complex_sum_error=closure,
                             normalized_squared_sum_error=abs(gram.sum()-squared)))
            components.append(terms)
        arrays[f"{arm}_components"] = np.stack(components)
        summaries[arm] = rows
    return arrays, summaries


def audit_early_exits(directory, band, truth, held_clean):
    """Evaluate actual early-stage maps offline, without changing online selection."""
    sources = np.r_[band.tx_angles, truth.high.heldout_angles]
    rows, raw = {}, {}
    for arm in ARMS[1:]:
        proof = json.loads((directory/f"{arm}.json").read_text(encoding="utf-8"))
        with np.load(directory/f"{arm}.npz", allow_pickle=False) as archive:
            if "stage_exit_materials" not in archive.files:
                rows[arm] = []
                continue
            materials = archive["stage_exit_materials"]
        exits = [event for event in proof["events"] if "optical_depth" in event]
        evaluated = []
        for event, material in zip(exits, materials, strict=True):
            if event["stage"] not in ("cie_0_exit", "cie_1_exit") or event["stage_updates"] == 0:
                continue
            started, cpu = perf_counter(), process_time()
            row = {k: event[k] for k in ("stage", "optical_depth", "stage_updates", "paid_wall")}
            row.update(score_material(material, truth.material))
            try:
                ports, evidence = predict(material, truth.side, band.electrical, sources, band.rx_angles)
            except RuntimeError as error:
                row.update(qualified=False, reason=str(error))
            else:
                row.update(qualified=True, original_forward=evidence,
                           train_error=relative(ports[:, :band.nt][band.mask], band.Y[band.mask]),
                           held_error=relative(ports[:, band.nt:], held_clean))
                raw[f"{arm}_{event['stage']}"] = ports
            row.update(offline_wall_s=perf_counter()-started, offline_CPU_s=process_time()-cpu)
            evaluated.append(row)
            print(f"EARLY EXIT {arm} {event['stage']} original train={row.get('train_error')} "
                  f"held={row.get('held_error')} qualified={row['qualified']}", flush=True)
        rows[arm] = evaluated
    return raw, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--side", type=int, required=True)
    parser.add_argument("--pair", type=Path, help="Sealed hopping pair to audit against the coarse reference")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-coarse", type=Path, help="Use a qualified coarse reference on identical observations")
    args = parser.parse_args()
    if not args.case.startswith("large_development_"):
        parser.error("Use an independent development case with sealed predictions")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.pair is not None:
        if not (args.pair/"paired_scores.json").is_file():
            raise ValueError("Both high-frequency arms must be closed and scored")
        load_sealed_materials(args.pair)
        arms = {arm: closed_checkpoints(args.pair, arm) for arm in ARMS[1:]}
    started, cpu = perf_counter(), process_time()
    online = load_online(args.data, args.case, args.side, include_low=False).high
    truth = load_offline(args.data, args.case, args.side)
    coarse, clean, coarse_held, held, proof = measure_ports(online, truth, args.reuse_coarse)
    arrays, summaries, early_fields, early_rows = {}, {}, {}, {}
    if args.pair is not None:
        arrays, summaries = decompose(arms, online, coarse, clean)
        early_fields, early_rows = audit_early_exits(args.pair, online, truth, held)
    _atomic_npz(args.out/"PORT_COMPONENTS.npz", train_mask=online.mask, train_tx=online.tx_index,
                rx=online.rx_index, held_tx=truth.high.heldout_index, coarse_train=coarse,
                fine_clean_train=clean, noisy_train=online.Y, coarse_held=coarse_held, fine_clean_held=held,
                terms=np.asarray(TERMS), **arrays, **early_fields)
    normalized_diff = float(np.linalg.norm(coarse_held-held)/np.linalg.norm(held))
    _atomic_json(args.out/"PORT_COMPONENTS.json", _json_ready(dict(
        case_id=args.case, side=args.side, electrical=online.electrical, term_order=TERMS,
        coarse_truth_audit=proof, coarse_truth_heldout_error=normalized_diff,
        coarse_truth_train_error=relative(coarse[online.mask], online.Y[online.mask]), arms=summaries,
        reused_coarse_reference=str(args.reuse_coarse) if args.reuse_coarse else None,
        early_stage_exit_offline_only=early_rows,
        wall_s=perf_counter()-started, CPU_s=process_time()-cpu,
        protocol="Auxiliary minus original may include ordinary CIE state inconsistency. "
                 "When auxiliary is unmeasured, the row starts at the original state by definition.")))
    print(f"COARSE REFERENCE {args.case} held={normalized_diff:.5f} "
          f"recorded checkpoints={sum(len(rows) for rows in summaries.values())}", flush=True)


if __name__ == "__main__":
    main()
