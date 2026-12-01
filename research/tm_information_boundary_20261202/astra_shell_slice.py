"""Resolve the radial continuous shell/air line at 601 contrasts for all main apertures."""
from pathlib import Path
import csv
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from astra_modal_check import cylinder_field


def full_splines(size):
    angle = np.arange(80)*2*np.pi/80
    k = 2*np.pi*size
    def solve(alpha):
        return cylinder_field(k,.5,2.0*alpha*(1+.05j),.9,angle,[0.],inner_radius=.34,incident_sign=-1).ravel()
    alphas = np.linspace(0,1.5,601)
    fields = np.array([solve(a) for a in alphas])
    return solve, alphas, fields


def run():
    wall, cpu = perf_counter(), process_time()
    root = Path(__file__).resolve().parent
    rows, curves = [], {}
    for size in (1,2.5,4,6):
        solve, alphas, fields = full_splines(size)
        # One-dimensional translationally invariant blocks exactly reproduce the 80x80 matrix.
        for aperture, n in ((360,80),(180,40),(90,20)):
            differences = np.subtract.outer(np.arange(n),np.arange(n)).ravel() % 80
            weights = np.bincount(differences,minlength=80)
            observed = fields[400]
            norm = np.vdot(observed,weights*observed).real
            residual = np.abs(fields-observed)**2 @ weights / norm / 2
            def loss(alpha):
                return np.sum(weights*abs(solve(alpha)-observed)**2)/norm/2
            derivative = (4*solve(1.e-6)-solve(2.e-6)-3*solve(0))/(2.e-6)
            air_proj = -np.real(fields.conj() @ (derivative*weights))/norm
            air_proj[0] = 0
            def slope(beta):
                return -np.vdot(solve(beta),derivative*weights).real/norm
            roots, minima = [], []
            for index in np.flatnonzero(air_proj[1:-1]*air_proj[2:]<0)+1:
                beta = brentq(slope,alphas[index],alphas[index+1])
                roots.append(beta)
            for index in np.flatnonzero((residual[1:-1]<residual[:-2])&(residual[1:-1]<residual[2:]))+1:
                fit = minimize_scalar(loss,bounds=(alphas[index-1],alphas[index+1]),method='bounded')
                minima.append(float(fit.x))
            rows.append(dict(D_over_lambda=size,aperture=aperture,
                             air_slope_beta1=slope(1.),air_finite_difference=(loss(1.e-5)-loss(0))/1.e-5,
                             interior_minima=' '.join(f'{x:.7f}' for x in minima),
                             air_slope_crossings_beta=' '.join(f'{x:.7f}' for x in roots),
                             first_positive_beta=min((float(alphas[i]) for i in np.flatnonzero(air_proj>0)),default=None)))
            curves[f'radial_loss_{size}_{aperture}']=residual
            curves[f'air_projection_{size}_{aperture}']=air_proj
        with (root/'astra_shell_slice.csv').open('w') as out:
            writer=csv.DictWriter(out,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    np.savez_compressed(root/'astra_shell_slice.npz',alpha=alphas,**curves)
    print('process and wall seconds',process_time()-cpu,perf_counter()-wall)
if __name__ == '__main__':
    run()
