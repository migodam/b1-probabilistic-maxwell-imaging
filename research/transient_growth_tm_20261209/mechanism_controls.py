"""Compare local physical mechanisms at the same realized current and field."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs
import torch

from dynamics import FOLLOWUP, NORMS, Orbit, unit
from observations import CASES, HORIZONS, KS, SEEDS, STEPS, model_for, noise
from run import arm_dir, update_for


def frozen_scattering(model, x):
    def apply(v):
        return x * model.G(v)

    def adj(v):
        return model.GH(x*v)

    def departure(v):
        return adj(apply(v)) - apply(adj(v))

    raw = np.random.default_rng(91)
    z = unit(raw.normal(size=x.size) + 1j*raw.normal(size=x.size))
    v = z.copy()
    for _ in range(24):
        z = unit(adj(apply(z)))
        v = unit(departure(departure(v)))
    lin = LinearOperator((x.size, x.size), matvec=apply, dtype=np.complex128)
    try:
        values, vectors = eigs(lin, k=3, ncv=26, maxiter=220, tol=1e-9, v0=z)
        status = "requested_ritz_pairs_returned"
    except ArpackNoConvergence as error:
        values, vectors = error.eigenvalues, error.eigenvectors
        status = "partial_ritz_pairs"
    order = np.argsort(-abs(values))
    return dict(norm_lower_bound=float(NORMS(apply(z))), departure_lower_bound=float(NORMS(departure(v))),
                rho=float(max(abs(values), default=0)), status=status,
                ritz_residuals=[float(NORMS(apply(vectors[:, i])-values[i]*vectors[:, i])) for i in order])


def repeated_measurement_ladder(orbit, case, diagnostic):
    """Check where the infinitesimal repeated-data trajectory predicts a finite replay."""
    y = orbit.op.Y.numpy()
    eta = orbit.sy * noise(SEEDS[0], y.shape)
    targets = sorted({*KS, FOLLOWUP[case]+1, STEPS})
    with np.load(diagnostic / "data_directions.npz") as saved:
        directions = {k: saved[f"state_{k}"][:orbit.metric.n] for k in targets}
    reference = [orbit.signature(orbit.op.update_info(state, first=(k==0))) for k,state in enumerate(orbit.states[:-1])]
    result = {}
    ladder = (1e-6, 1e-8, 1e-10, 1e-12) if case == "austria_c4" else (1e-6, 1e-8, 1e-10)
    for amplitude in ladder:
        plus = update_for(orbit.geo,orbit.obs,"cie",y+amplitude*eta)
        minus = update_for(orbit.geo,orbit.obs,"cie",y-amplitude*eta)
        p, q = plus.initial(), minus.initial()
        sp, sq = np.zeros(4,int), np.zeros(4,int)
        report = {}
        for k in range(1,STEPS+1):
            p, tp = plus.step_with_info(p, first=(k==1))
            q, tq = minus.step_with_info(q, first=(k==1))
            for counts, info in ((sp,tp),(sq,tq)):
                counts += [np.count_nonzero(a!=b) for a,b in zip(orbit.signature(info),reference[k-1])]
            if k in targets:
                value = (p[0]-q[0]).numpy()/(2*amplitude*orbit.sx)
                d = directions[k]
                report[k] = dict(ad_gain=float(NORMS(d)), central_gain=float(NORMS(value)),
                                 relative_error=float(NORMS(value-d)/max(NORMS(d),1e-300)),
                                 changes_plus=sp.tolist(),changes_minus=sq.tolist())
        result[amplitude] = report
    finite = {}
    store = arm_dir(orbit.root,case,"cie")
    for noise_pct in (0.1,1):
        with np.load(store/f"noise{noise_pct:g}_seed{SEEDS[0]}.npz") as wave, np.load(store/"clean.npz") as clean:
            traces = []
            for k in targets:
                data = wave["update"][:k]
                ref = clean["update"][:k]
                x_change = np.count_nonzero((wave["x"][1:k+1] <= 0) != (clean["x"][1:k+1] <= 0))
                traces.append(dict(k=k, pr_zero=int(np.count_nonzero((data[:,1]<=0)!=(ref[:,1]<=0))),
                                   pr_descent_restart=int(np.count_nonzero(data[:,2]!=ref[:,2])),
                                   lower_box_visits=int(x_change)))
            finite[noise_pct] = traces
    return dict(central_ladder=result, measured_branch_changes=finite)


def diagnose(root, case):
    orbit = Orbit(root, case, "cie")
    model = model_for(orbit.obs)
    ordinary = update_for(orbit.geo, orbit.obs, "tsom")
    reports = {}
    for k in (FOLLOWUP[case],40):
        folder = root / "diagnostics" / case / "cie"
        with np.load(folder/f"directions_{k}.npz") as data:
            dj, de = (torch.from_numpy(data[f"d{key}"]) for key in ("J","E"))
            x, j, e = orbit.op.observe(orbit.states[k+1])
            ref = torch.from_numpy(data["dx"])
            direction = data["right_state"]
        offsets = {}
        for method,op in (("lsie", ordinary),("cie",orbit.op)):
            f = lambda a,b: op._readout(a,b,x)[0]
            with torch.no_grad():
                material, delta = torch.func.jvp(f,(j,e),(dj,de))
                _, delta_j_only = torch.func.jvp(f,(j,e),(dj,torch.zeros_like(de)))
            rank = np.argsort(-ref.numpy()**2)[:5]
            offsets[method] = dict(output_direction_gain=float(torch.linalg.vector_norm(delta)/orbit.sx),
                                   current_only_gain=float(torch.linalg.vector_norm(delta_j_only)/orbit.sx),
                                   local_material_on_cie_top_five=material.numpy()[rank].tolist(),
                                   top_five_cells=rank.tolist(),
                                   same_gold_perturbation_cosine=float(np.dot(unit(delta.numpy()), unit(ref.numpy()))),
                                   fraction_top_voxel=float(np.max(delta.numpy()**2)/max(NORMS(delta.numpy())**2,1e-300)))
        actual, fixed = direction.copy(), direction.copy()
        gains = {}
        for h in range(1,11):
            actual = orbit.map(k+h-1).apply(actual)
            fixed = orbit.map(k).apply(fixed)
            if h in HORIZONS:
                gains[h] = dict(same_vector_actual=orbit.metric.output_norms(actual),
                                same_vector_frozen=orbit.metric.output_norms(fixed))
        orbit.cached.clear()
        reports[k] = dict(same_fields=offsets,frozen_physical_XG=frozen_scattering(model,orbit.states[k][0].numpy()),
                          same_full_state_input=gains)
    reports["data_ladder"] = repeated_measurement_ladder(orbit,case,folder)
    f = root / "diagnostics" / case / "same_field.json"
    f.write_text(json.dumps(reports,indent=2)+"\n")
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--case",choices=CASES,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(diagnose(args.folder,args.case)))
