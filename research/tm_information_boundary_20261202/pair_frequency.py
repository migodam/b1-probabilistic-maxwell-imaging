"""Exact continuous shell-pair separation under an added measured frequency."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from astra_modal_check import cylinder_field
from frequency_relay import LADDER


HERE=Path(__file__).resolve().parent


def analyze():
    with (HERE/"astra_equal_norm.csv").open(newline="") as f:
        pairs=[x for x in csv.DictReader(f) if x["ratio0_0.25"] and float(x["size"])==6]
    rows=[]
    a=(np.arange(80)+.5)*2*np.pi/80-np.pi
    for row in pairs:
        aperture=int(row["aperture"])
        theta=a[np.abs(a)<aperture*np.pi/360]
        for size in LADDER:
            args=dict(k=2*np.pi*size,outer_radius=.5,rx_radius=.9,angles_rx=theta,
                      angles_tx=theta,inner_radius=.34,incident_sign=-1)
            f0=cylinder_field(**args,shell_contrast=2*(1+.05j))
            f1=cylinder_field(**args,shell_contrast=float(row["shell_alt"])*(1+.05j),
                              core_contrast=.5*(1+.05j))
            norm0,norm1=np.linalg.norm(f0),np.linalg.norm(f1)
            threshold=np.linalg.norm(f0-f1)/(norm0+norm1)
            rows.append(dict(target=float(row["size"]),aperture=aperture,extra_frequency=size,
                             same_material_shell0=2,same_material_shell1=row["shell_alt"],core_gap=.5,
                             residual_threshold=threshold,balls_disjoint_at_25pct=bool(threshold>.25),
                             rel_clean_norm_difference=abs(norm1-norm0)/norm0))
    return rows


if __name__=="__main__":
    result=analyze()
    with (HERE/"pair_frequency.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(result[0])); wr.writeheader(); wr.writerows(result)
