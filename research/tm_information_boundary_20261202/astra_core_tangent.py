"""Continuous Mie directional SNR, conditioned on one unknown shell amplitude."""
from pathlib import Path
import csv
import numpy as np
from astra_modal_check import cylinder_field


def run():
    root=Path(__file__).resolve().parent
    a=(np.arange(80)+.5)*2*np.pi/80-np.pi
    rows=[]
    contrast=1+.05j
    for size in (1,2.5,4,6):
        def field(core,shell):
            return cylinder_field(2*np.pi*size,.5,shell*contrast,.9,a,a,.34,core*contrast,incident_sign=-1).T
        base=field(0,2)
        def derivatives(h):
            return ((-3*base+4*field(h,2)-field(2*h,2))/(2*h),
                    (field(0,2+h)-field(0,2-h))/(2*h))
        coarse=derivatives(2e-4)
        fine=derivatives(1e-4)
        material_unit=.10
        for aperture in (360,180,90):
            mask=np.ix_(abs(a)<aperture*np.pi/360,abs(a)<aperture*np.pi/360)
            v,w=(x[mask].ravel() for x in fine)
            v0,w0=(x[mask].ravel() for x in coarse)
            beta=-np.vdot(w,v).real/np.vdot(w,w).real
            y0=base[mask].ravel()
            iso_norm_beta=-np.vdot(y0,v).real/np.vdot(y0,w).real
            for rho in (.01,.10,.25):
                std=rho*np.linalg.norm(base[mask])/np.sqrt(2*v.size)
                rows.append(dict(size=size,aperture=aperture,rho=rho,core_amplitude=material_unit,
                            known_shell_SNR=material_unit*np.linalg.norm(v)/std,
                            one_unknown_shell_SNR=material_unit*np.linalg.norm(v+beta*w)/std,
                            compensating_shell_change=material_unit*beta,
                            equal_clean_norm_shell_change=material_unit*iso_norm_beta,
                            equal_clean_norm_tangent_SNR=material_unit*np.linalg.norm(v+iso_norm_beta*w)/std,
                            core_derivative_relative_h2=np.linalg.norm(v-v0)/np.linalg.norm(v),
                            shell_derivative_relative_h2=np.linalg.norm(w-w0)/np.linalg.norm(w)))
    with (root/'astra_core_tangent.csv').open('w') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
if __name__ == '__main__':
    run()
