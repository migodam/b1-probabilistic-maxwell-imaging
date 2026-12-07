"""Signed wave and received loss shares defined by frozen interventions."""

import argparse
import json
from pathlib import Path

import numpy as np


def shares(raw, case, order, trace=None):
    mask = raw["hold"].astype(bool)
    reference = raw[case+"_reference"][mask]
    original = raw[f"{case}_near0_native0"][mask]
    d = raw[f"{case}_near0_native{order}"][mask]
    n = raw[f"{case}_near1_native0"][mask]
    joint = raw[f"{case}_near1_native{order}"][mask]
    d_d = ((original-d)+(n-joint))/2
    d_n = ((original-n)+(d-joint))/2
    if trace is None:
        blocks = [d_d,d_n,joint-reference]
        names = ["dispersion","near","residual_after_both"]
    else:
        value = trace[mask]
        blocks = [d_d,d_n,joint-value,value-reference]
        names = ["dispersion","near","remaining_trace_route_difference","final_residual"]
    errors = np.array(blocks)
    gram = (errors.conj() @ errors.T).real
    r = original-reference
    square = float(np.linalg.norm(r)**2)
    loss_d = np.linalg.norm(d-reference)**2/square
    loss_n = np.linalg.norm(n-reference)**2/square
    loss_joint = np.linalg.norm(joint-reference)**2/square
    sd = (1-loss_d+loss_n-loss_joint)/2
    sn = (1-loss_n+loss_d-loss_joint)/2
    frac = gram.sum(axis=1)/square
    energy = dict(dispersion=float(100*sd),near=float(100*sn))
    if trace is not None:
        leave = np.linalg.norm(trace[mask]-reference)**2/square
        energy.update(remaining_trace_route_difference=float(100*(loss_joint-leave)),
                      final_residual=float(100*leave))
    else:
        energy['leftover'] = float(100*loss_joint)
    return dict(epsilon=case,order=order,names=names,
                projected_percent=(100*frac).tolist(),gram_percent=(100*gram/square).tolist(),
                wave_telescoping_relative=float(np.linalg.norm(errors.sum(axis=0)-r)/np.linalg.norm(r)),
                energy_shapley_percent=energy,
                energy_interaction_percent=float(100*(loss_d+loss_n-1-loss_joint)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--trace",type=Path,help="raw trace packet from the frozen 24-grid gate")
    parser.add_argument("--l",type=int,default=5,help="trace basis order to combine")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    with np.load(args.packet,allow_pickle=False) as packet:
        if args.trace:
            with np.load(args.trace,allow_pickle=False) as tr:
                results = []
                for case, prefix in (("e086","8p6"),("e120","12p0")):
                    declared, independent = packet[case+"_reference"], tr[prefix+"_truth"]
                    difference = float(np.linalg.norm(declared-independent))
                    if difference > 5e-12:
                        raise ValueError(f"Reference or chart mismatch for {case}, error {difference}")
                    for order in (2,4):
                        value = shares(packet,case,order,tr[f"{prefix}_n24_l{args.l}"])
                        value.update(reference_absolute_norm_difference=difference, trace_order=args.l)
                        results.append(value)
        else:
            results = [shares(packet,case,order) for case in ("e086","e120") for order in (2,4)]
    result = json.dumps(results, indent=2)+"\n"
    if args.out:
        args.out.write_text(result)
    print(result,end="")
