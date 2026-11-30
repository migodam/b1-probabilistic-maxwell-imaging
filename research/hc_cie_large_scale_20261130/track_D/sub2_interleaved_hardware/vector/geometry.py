"""Target-free Ewald-cell coverage, actual polarized Born spectrum and physical audit."""
from itertools import product

from scipy.linalg import svd

from d2_vector import (
    CONFIG, K, LAYOUTS, ROOT, SIGMA, SURFACES, WIDTH, family_operators, holdout,
    layout_roles, np, npy, perf_counter, process_time, receipt, receiver_block,
    relative, save_npz, solve, source_block, stamp, supports, t, write_json
)
from hardware_metrics import ewald_metrics, realified_spectrum, unordered_channels


def physical_tasks(n):
    cell_shift = np.pi*(np.arange(n)+.5)/n
    basis = np.vstack([np.ones(n),np.sqrt(2)*np.cos(cell_shift),
                       np.sqrt(2)*np.cos(2*cell_shift)])
    products = [
        np.einsum("i,j,k->ijk",basis[p],basis[q],basis[r]).ravel()
        for p,q,r in product(range(3),repeat=3)
    ]
    return np.stack(products,axis=1)/np.sqrt(WIDTH**3)


def born_matrix(source, receiver, n):
    b = npy(source).astype(complex).reshape(n**3,3,-1)
    s = npy(receiver).astype(complex).reshape(receiver.shape[0],n**3,3)
    # Physically the derivative is a contracted Cartesian component sum per material voxel.
    return np.einsum("rni,nis->rsn",s,b).reshape(-1,n**3)


def ball_denominator():
    step = 2*np.pi/WIDTH
    kmax = int(np.ceil(2*K/step+.5))
    coords = np.array(list(product(range(-kmax,kmax+1),repeat=3)))
    closest = step*np.maximum(np.abs(coords)-.5,0.)
    return int(np.count_nonzero(np.linalg.norm(closest,axis=1)<=2*K))


def physical_audit(model, pos, pol, tx, rx, source, receiver, born):
    begin = stamp(model)
    radial = np.linalg.norm(model.pts,axis=1)
    material = .35 + .7*np.exp(-(radial/.15)**2)
    current, forward_resid = solve(model,t(material).real,source)
    actual = npy(receiver @ current)
    reverse_b = source_block(model,pos[rx],pol[rx])
    reverse_s = receiver_block(model,pos[tx],pol[tx])
    reverse_current, reciprocal_resid = solve(model,t(material).real,reverse_b)
    reversed_field = npy(reverse_s @ reverse_current).T
    born_prediction = born@material
    born_trials = {}
    for eps in (.002,.001):
        perturbation, cert = solve(model,t(eps*material).real,source)
        actual_derivative = npy(receiver@perturbation).ravel()/eps
        born_trials[str(eps)] = dict(
            relative_to_born=relative(actual_derivative,born_prediction), solve_resid=cert)
    orthogonality = pol@pol.transpose(0,2,1)
    return dict(
        isolated_dipole_moment_norm_error=float(abs(orthogonality-np.eye(2)).max()),
        reciprocity_relative=relative(reversed_field,actual),
        reciprocity_forward_residual=forward_resid, reciprocal_solve_residual=reciprocal_resid,
        born_derivative_trials=born_trials,cost=receipt(model,begin)
    )


def describe():
    wall,cpu = perf_counter(),process_time()
    n = CONFIG["coarse_n"]
    model, maps, _ = family_operators(n)
    q_modes = physical_tasks(n)
    task_orthogonality = float(np.max(abs(model.h**3*(q_modes.T@q_modes)-np.eye(27))))
    global_denom = ball_denominator()
    report = dict(
        physical_task_orthogonality_error=task_orthogonality,
        global_ewald_boxes=global_denom, noise_rms=SIGMA, surfaces={}
    )
    for surface in SURFACES:
        pos, pol = supports(surface)
        available = ewald_metrics(pos,pos,K,[WIDTH]*3,np.triu(np.ones((24,24),bool),k=1))
        surf_results = report["surfaces"][surface] = dict(
            positions_lambda=pos.tolist(),
            dipole_polarizations=pol.tolist(),
            eligible_pool_unique_physical_pairs=276,
            ewald_boxes_reachable_by_full_pool=available["occupied"],
            layouts={}
        )
        full_by_layout,directed_by_layout={},{}
        for layout in LAYOUTS:
            tx,rx = layout_roles(layout)
            st, sr = maps[surface,layout]
            mask=np.ones((len(rx),len(tx)),bool)
            _,_,directed,physical_edges = unordered_channels(tx.tolist(),rx.tolist(),mask)
            directed_by_layout[layout]=set(directed)
            tx_pol = [(int(p),i) for p in tx for i in range(2)]
            rx_pol = [(int(p),i) for p in rx for i in range(2)]
            _,_,_,polarized = unordered_channels(tx_pol,rx_pol,np.ones((32,16),bool))
            assert len(set(physical_edges))==128 and len(set(polarized))==512
            spectra = ewald_metrics(pos[tx],pos[rx],K,[WIDTH]*3)
            d0 = born_matrix(st,sr,n)
            restricted = d0@q_modes
            singular = realified_spectrum(restricted,SIGMA)
            full = np.sqrt(2./model.h**3)/SIGMA
            full_nodes = svd(full*np.vstack((d0.real,d0.imag)),compute_uv=False,
                             overwrite_a=True,check_finite=False)
            full_by_layout[layout]=full_nodes
            diagnostic = physical_audit(model,pos,pol,tx,rx,st,sr,d0)
            ewald_set = set(map(tuple,spectra["bins"]))
            eligible_set = set(map(tuple,available["bins"]))
            assert ewald_set<=eligible_set
            standoff = np.linalg.norm(np.maximum(np.abs(pos)-WIDTH/2,0),axis=1)
            center_distance = np.linalg.norm(pos,axis=1)
            surf_results["layouts"][layout] = dict(
                tx_site=tx.tolist(),rx_site=rx.tolist(),
                transmit_contact_norm_lambda=center_distance[tx].tolist(),
                receive_contact_norm_lambda=center_distance[rx].tolist(),
                min_standoff_to_cube_tx_rx=[float(standoff[tx].min()),float(standoff[rx].min())],
                max_standoff_to_cube_tx_rx=[float(standoff[tx].max()),float(standoff[rx].max())],
                spatial_edge_count=len(set(physical_edges)),
                polarized_edge_count=len(set(polarized)),
                occupied_ewald_cells=spectra["occupied"],
                ewald_global_coverage=spectra["occupied"]/global_denom,
                ewald_surface_pool_coverage=spectra["occupied"]/available["occupied"],
                occupied_ewald_cell_volume=spectra["occupied_measure"],
                ewald_q_rms_spreads=spectra["q_rms_spread"].tolist(),
                white_born_task_min_sv=float(singular[-1]),
                white_born_task_max_sv=float(singular[0]),
                white_born_task_median_sv=float(np.median(singular)),
                white_born_full_rank_at_5pct=int(np.sum(full_nodes>=.05*full_nodes[0])),
                physical_audit=diagnostic
            )
            save_npz(ROOT/"geometry"/f"{surface}_{layout}.npz",
                     q=spectra["q"],q_bins=spectra["bins"],q_step=spectra["step"],
                     eligible_pool_bins=available["bins"],tx=pos[tx],rx=pos[rx],
                     tx_pol=pol[tx],rx_pol=pol[rx],
                     physical_edges=physical_edges,polarized_edges=polarized,
                     born_task_min_modes=singular,born_full_spectrum=full_nodes,
                     task_modes=q_modes)
        c,h=(directed_by_layout[l] for l in LAYOUTS)
        direct=len(c&h)
        reversed_roles=len(c&{(r,t) for t,r in h})
        cutoff=.05*full_by_layout["contiguous"][0]
        surf_results["layout_comparison"]=dict(
            common_unordered_spatial_edges=direct+reversed_roles,
            common_directed_spatial_edges=direct,
            shared_spatial_edges_with_reversed_roles=reversed_roles,
            replaced_spatial_edges=128-direct-reversed_roles,
            full_mode_count_at_common_05_contiguous_peak={
                l:int(np.sum(full_by_layout[l]>=cutoff)) for l in LAYOUTS},
        )
    tx_h,rx_h = holdout()
    report["holdout"] = dict(tx=tx_h[0].tolist(),rx=rx_h[0].tolist(),n_spatial=16,n_polarized=64)
    report.update(wall_s=perf_counter()-wall,cpu_s=process_time()-cpu)
    write_json(ROOT/"geometry"/"summary.json",report)


if __name__=="__main__":
    describe()
