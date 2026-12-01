"""Offline CIE-I compression and actual fixed-material least-squares spectra, on closed_shell__full."""

import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.linalg import eigvals, svd, svdvals
from scipy.spatial.distance import cdist
from scipy.special import hankel1, j1
from threadpoolctl import threadpool_limits

from check_astra_theory import geometry


def evaluate(stage):
    case = geometry(stage/'private'/'closed_shell.npz')
    with np.load(stage/'public'/'closed_shell__full.npz', allow_pickle=False) as obs:
        n, k, width = int(obs['n']), float(obs['k']), float(obs['width'])
        Y = obs['Y']
        receivers = obs['rx_xy']
    axis = (np.arange(n) + .5 - n/2) * width/n
    xx, yy = np.meshgrid(axis, axis)
    centers = np.column_stack((xx.ravel(), yy.ravel()))
    ka = k*width/(n*np.sqrt(np.pi))
    S = .5j*np.pi*ka*j1(ka)*hankel1(0, k*cdist(receivers, centers))
    _, singular, right = svd(S, full_matrices=False, check_finite=False)
    V = right[singular > .1*singular[0]].conj().T
    rr, cc = np.indices((n,n))
    Ynorm = np.linalg.norm(Y[:, 0])
    Bnorm = np.linalg.norm(case.beams[:, case.training_sources[0]])
    for beta, corner in ((8., 5), (.5, 10)):
        frequencies = np.r_[np.arange(corner), np.arange(n-corner, n)]
        fr, fc = np.meshgrid(frequencies, frequencies, indexing='ij')
        F = np.exp((2j*np.pi/n)*(rr.reshape(-1,1)*fr.ravel() + cc.reshape(-1,1)*fc.ravel()))/n
        dark = F - V@(V.conj().T@F)
        for name, W in (('hard', dark), ('soft', np.column_stack((dark, V)))):
            orthogonal, wsing, _ = svd(W, full_matrices=False, check_finite=False)
            rank = np.count_nonzero(wsing > max(W.shape)*np.finfo(float).eps*wsing[0])
            Q = orthogonal[:, :rank]
            SW = S@W
            for gamma in (0., .60):
                z = (1+1j*gamma)*case.contrast
                c = z/(1+beta*z)
                def in_support(columns):
                    return c[:, None]*(case.green_to_grid.T@columns + beta*columns[case.active])
                compressed = Q[case.active].conj().T @ in_support(Q)
                roots = eigvals(compressed, check_finite=False)
                state = W.copy()
                state[case.active] -= in_support(W)
                design = np.vstack((SW/Ynorm, beta*state/Bnorm))
                normal_factors = svdvals(design, check_finite=False)
                # A single column-column quadratic form verifies the complex-coordinate normal action.
                coeff = np.ones(W.shape[1], complex)/np.sqrt(W.shape[1])
                rhs_sq = np.linalg.norm(SW @ coeff)**2/Ynorm**2 + (beta*np.linalg.norm(state @ coeff)/Bnorm)**2
                np.testing.assert_allclose(np.linalg.norm(design@coeff)**2, rhs_sq, rtol=1e-11)
                yield dict(observation='closed_shell__full', physical_material='true coarse contrast', source_column=0,
                           beta=beta, fourier_corner=corner, gamma=gamma, current_space=name, visible_rank=V.shape[1],
                           columns=W.shape[1], rank_W=rank, W_smallest_sv=wsing[-1],
                           compressed_fixed_point_radius=max(abs(roots)),
                           compression_distance_one=min(abs(1-roots)),
                           native_normal_lambda_min=normal_factors[-1]**2,
                           native_normal_lambda_max=normal_factors[0]**2,
                           native_normal_cond_2=(normal_factors[0]/normal_factors[-1])**2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    parser.add_argument('output_csv', type=Path)
    args = parser.parse_args()
    start = process_time()
    with threadpool_limits(limits=1):
        rows = list(evaluate(args.stage))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} rows, {process_time()-start:.2f} process CPU seconds')


if __name__ == '__main__':
    main()
