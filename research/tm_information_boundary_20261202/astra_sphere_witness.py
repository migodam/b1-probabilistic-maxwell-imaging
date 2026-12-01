"""Construct one exact-energy reading admissible for both continuous shell fields."""
from pathlib import Path
import csv
import numpy as np


def run():
    root=Path(__file__).resolve().parent
    fields=np.load(root/'astra_modal_fields.npz')
    angles=(np.arange(80)+.5)*2*np.pi/80-np.pi
    rows, readings=[], {}
    for size in (1,2.5,4,6):
        for aperture in (360,180,90):
            included=abs(angles)<aperture*np.pi/360
            mask=np.ix_(included,included)
            y0=fields[f'tm01_{size}_reference'][mask]
            y1=fields[f'tm01_{size}_core05'][mask]
            delta=y1-y0
            distance=np.linalg.norm(delta)
            for rho in (.01,.1,.25):
                r0,r1=rho*np.linalg.norm(y0),rho*np.linalg.norm(y1)
                if not abs(r0-r1)<=distance<=r0+r1:
                    continue
                direction=delta/distance
                # Complex multiplication by i is a unit orthogonal direction for the real inner product.
                along=(r0*r0-r1*r1+distance**2)/(2*distance)
                perp=np.sqrt(max(0,r0*r0-along**2))
                y=y0+(along+1j*perp)*direction
                key=f'tm01_D{size}_A{aperture}_rho{rho}'
                readings[key]=y
                rows.append(dict(key=key,core_shift=.5,alpha0=np.linalg.norm(y-y0)/r0,alpha1=np.linalg.norm(y-y1)/r1))
    with (root/'astra_sphere_witness.csv').open('w') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(root/'astra_sphere_readings.npz',**readings)
if __name__ == '__main__':
    run()
