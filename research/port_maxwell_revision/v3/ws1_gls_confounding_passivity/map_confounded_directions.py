"""Map whitened receiver eigenvectors back to actual material perturbations."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from threadpoolctl import threadpool_limits

from ws1_common import (Budget, COARSE_SIDE, P04_DIR, WS1_DIR, atomic_npz, build_front_end,
                        dump_json, read_npz)
from run_task_b_confounding import realify_complex_matrix, spatial_mode_metrics


def loss_fraction(design, q, direction):
    wave=design@direction
    return float((wave @ q @ wave) / (wave @ wave))


def modes_in_subspace(design,q,available,xy,lossy):
    local=design[:,available]
    rows=local.shape[0]
    n_modes=min(48,rows,local.shape[1])
    values,u=eigh(local@local.T,subset_by_index=[rows-n_modes,rows-1],check_finite=False)
    select=values>values[-1]*1e-12
    values,u=values[select][::-1],u[:,select][:,::-1]
    # SVD right factor V = J^T U Sigma^{-1}.
    v=(local.T@u)/np.sqrt(values)
    receiver=q@u
    alpha,coeff=eigh((u.T@receiver+receiver.T@u)/2,check_finite=False)
    result={}
    maps={}
    for label,index in (("largest_loss",-1),("smallest_loss",0)):
        w=coeff[:,index]
        # The desired normalized receiver direction is U w, so J delta_x = U w.
        correct_local=v@(w/np.sqrt(values))
        historical_local=v@w
        f_correct=loss_fraction(local,q,correct_local)
        f_historical=loss_fraction(local,q,historical_local)
        actual=local@correct_local
        mode=np.zeros(design.shape[1])
        mode[available]=correct_local/np.linalg.norm(correct_local)
        assert abs(f_correct-alpha[index]) < 2e-9
        record=dict(receiver_eigenvalue=float(alpha[index]),
                    recovered_material_loss=f_correct, unscaled_backprojection_loss=f_historical,
                    receiver_direction_relative_error=float(np.linalg.norm(actual-u@w)),
                    normalized_material_mode_norm=float(np.linalg.norm(mode)),
                    material_sensitivity_at_unit_perturbation=float(np.linalg.norm(design @ mode)),
                    **spatial_mode_metrics(mode,xy,lossy))
        result[label]=record
        maps[label]=mode
    return {"subspace_dimension":int(len(values)),"allowed_variables":int(sum(available)),**result},maps


def analysis_one(fit, offline, case):
    adapter,_=build_front_end(fit,case,"F2_fixed_gls",Budget(90,120))
    block, term=adapter.block,adapter.term
    chi=offline["chi_coarse"][case].ravel()
    lossy=bool(fit["material_box_imag_upper"][case]>0)
    state=block.state(chi)
    delta=block.forward(chi,state)
    point=term.evaluate(delta,term.link)
    j_eta=term.nuisance_jacobian(point)
    j_target=j_eta[-delta.size:]
    normal=j_eta.conj().T@j_eta
    nuisance=j_target@cho_solve(cho_factor((normal+normal.conj().T)/2, lower=True,check_finite=False),
                                j_target.conj().T,check_finite=False)
    q=realify_complex_matrix((nuisance+nuisance.conj().T)/2)
    material_full=term.data_jacobian(point,block.diagonal_jacobian(chi,state))
    design=realify_complex_matrix(material_full[-delta.size:],complex_cols=lossy)
    all_rows=np.ones(design.shape[1],dtype=bool)
    tolerance=1e-8
    interior_real=(chi.real>tolerance)&(chi.real<fit["material_box_real_upper"][case]-tolerance)
    interior_loss=(chi.imag>tolerance)&(chi.imag<fit["material_box_imag_upper"][case]-tolerance)
    free=np.r_[interior_real,interior_loss] if lossy else interior_real
    xy=offline["coarse_xy"]
    ambient, am=modes_in_subspace(design,q,all_rows,xy,lossy)
    box_inside, bm=modes_in_subspace(design,q,free,xy,lossy)
    maps={f"unconstrained_{key}":a for key,a in am.items()}
    maps.update({f"box_interior_{key}":a for key,a in bm.items()})
    maps["truth"]=chi
    maps["has_loss_coordinate"]=np.array(lossy)
    return dict(ambient=ambient,interior=box_inside),maps


def main():
    fit=read_npz(P04_DIR/"data/fit_observations.npz")
    offline=read_npz(P04_DIR/"data/offline_truth_and_circuit.npz")
    values,maps={},{}
    with threadpool_limits(1):
        for case,name in enumerate(fit["scenario_ids"]):
            values[str(name)],arrays=analysis_one(fit,offline,case)
            maps.update({f"{name}__{key}":value for key,value in arrays.items()})
            print(name, values[str(name)]['ambient']['largest_loss']['recovered_material_loss'],
                  values[str(name)]['interior']['largest_loss']['recovered_material_loss'],flush=True)
    dump_json(WS1_DIR/"corrected_material_directions.json",dict(
        scope="350 MHz fixed GLS linearization at coarse truth, eight simulation conditions",
        mapping="J_X^T U diag(1/sigma^2) w", top_receiver_modes=48,
        interior_rule="freeze coordinates numerically at a public material-box bound", rows=values))
    atomic_npz(WS1_DIR/"corrected_material_directions.npz",maps)


if __name__=="__main__":
    main()
