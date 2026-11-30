"""D2 geometry and original SRAP vector dyadic operators with interchangeable port maps."""
import json
import os
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT/"FREEZE.json").read_text())
PROJECT = ROOT.parents[4] if len(ROOT.parents)>4 else None
SRAP = Path(os.environ["SRAP_VECTOR_DIR"]) if "SRAP_VECTOR_DIR" in os.environ else (
    PROJECT/"research/srap_cie_array_study_20261121/vector")
TRACK4 = Path(os.environ["TRACK4_VECTOR_DIR"]) if "TRACK4_VECTOR_DIR" in os.environ else (
    PROJECT/".artifacts/hc_cie_parallel_20261129/track4_array_wavefront/vector")
METRICS = Path(os.environ["D2_METRICS_DIR"]) if "D2_METRICS_DIR" in os.environ else ROOT.parent
for folder in (METRICS, TRACK4, SRAP):
    sys.path.insert(0,str(folder))
from physics import Model, green, npy, t, torch

WIDTH = CONFIG["width_lambda"]
K = CONFIG["k_lambda"]
SIGMA = CONFIG["noise_rms"]
TOL = CONFIG["inverse"]["solve_tol"]
SURFACES = CONFIG["surfaces"]
LAYOUTS = CONFIG["layouts"]


def write_json(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_name(f".{path.name}.tmp")
    pending.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    pending.replace(path)


def save_npz(path, **items):
    path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_name(f".{path.name}.tmp.npz")
    np.savez_compressed(pending,**items)
    pending.replace(path)


def cases():
    for index in CONFIG["objects"]:
        for surface in SURFACES:
            for layout in LAYOUTS:
                yield index,surface,layout,f"{surface}_{layout}_{index:02d}"


def supports(surface):
    """All 24 identical role-eligible physical ports on the chosen surface."""
    height = .9*np.repeat([.125,.375,.625,.875],6)
    azimuth = 2*np.pi*np.tile(np.arange(6)/6,4)
    if surface=="hemisphere":
        radius = np.sqrt(.9**2-height**2)
    elif surface=="cylinder":
        radius = np.sqrt(.9**2-height[0]**2)
    else:
        raise ValueError(surface)
    pos = np.column_stack((radius*np.cos(azimuth),radius*np.sin(azimuth),height))
    az_pol = np.column_stack((-np.sin(azimuth),np.cos(azimuth),np.zeros(24)))
    if surface=="hemisphere":
        second = np.cross(pos/.9,az_pol)
    else:
        second = np.tile([0.,0.,1.],(24,1))
    return pos,np.stack((az_pol,second),axis=1)


def layout_roles(layout):
    if layout=="contiguous":
        transmit = np.array([6*j+i for j in range(4) for i in (0,1)])
    elif layout=="helical":
        transmit = np.array([6*j+i for j in range(4) for i in sorted((j%6,(j+3)%6))])
    else:
        raise ValueError(layout)
    return transmit,np.setdiff1d(np.arange(24),transmit)


def holdout():
    """An independent double-holdout with both physical role banks unseen."""
    def positions(turn):
        z = np.array([.15,.35,.60,.80])
        phi = 2*np.pi*np.asarray(turn)
        rho = np.sqrt(1-z*z)
        normal = np.stack((rho*np.cos(phi),rho*np.sin(phi),z),1)
        az = np.stack((-np.sin(phi),np.cos(phi),np.zeros_like(z)),1)
        return 1.05*normal,np.stack((az,np.cross(normal,az)),1)
    return positions([.07,.30,.56,.78]),positions([.18,.42,.67,.93])


def source_block(model, position, polarization):
    dipole = green(model.pts[:,None,:]-position[None,:,:])
    source = np.einsum("nsij,soj->niso",dipole,polarization)
    return t(source.reshape(model.M,-1))


def receiver_block(model, position, polarization):
    dipole = green(position[:,None,:]-model.pts[None,:,:])
    receive = model.h**3 * np.einsum("roi,rnij->ronj",polarization,dipole)
    return t(receive.reshape(-1,model.M).copy())


def family_operators(n):
    """Build the inherited dyadic convolution once and cache the four port blocks."""
    operator = Model(n,"hemi")
    maps = {}
    for surface in SURFACES:
        p,v = supports(surface)
        for layout in LAYOUTS:
            tx,rx = layout_roles(layout)
            maps[surface,layout] = source_block(operator,p[tx],v[tx]),receiver_block(operator,p[rx],v[rx])
    tx,rx = holdout()
    held = source_block(operator,*tx),receiver_block(operator,*rx)
    return operator,maps,held


def solve(model, chi, source):
    return model.solve(chi,chi.repeat_interleave(3)[:,None]*source,tol=TOL)


def stamp(model):
    return perf_counter(),process_time(),Counter(model.count)


def receipt(model, begin):
    wall,cpu,counts = begin
    return dict(wall_s=perf_counter()-wall,cpu_s=process_time()-cpu,
                calls=dict(model.count-counts))


def relative(prediction, truth):
    return float(np.linalg.norm(prediction-truth)/np.linalg.norm(truth))
