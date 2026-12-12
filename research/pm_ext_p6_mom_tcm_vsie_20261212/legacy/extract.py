"""Compress the published V6.1/V7 arrays into a small, standalone replay packet.

Optional upstream rebuild. Run in the original directory structure after unpacking
both releases (including .artifacts). replay.py uses only the packet this writes.
"""
import os
for flag in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[flag] = '1'
import csv
import json
from pathlib import Path
import platform
import resource
import sys
import time
sys.dont_write_bytecode = True
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / 'research' / 'port_maxwell_highq_parasitic_20261209'
RECORD = ROOT / '.artifacts' / OLD.name
V7 = OLD.parent / 'port_maxwell_info_cavity_codesign_20261210' / 'evidence'
BASE = OLD.parent / 'port_maxwell_parasitic_ceiling_break_20261209'
IN = HERE / 'inputs'
sys.path[0:0] = [str(OLD), str(BASE)]
import window
import design
import network
import geometry


def load_csv(path):
    with path.open(encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def save_csv(path, rows):
    with path.open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def extract_v61():
    archive = np.load(BASE / 'evidence' / 'legal_3d.npz', allow_pickle=False)
    codes = archive['p4_code'][:30]
    packet = dict(codes=codes, active=archive['p4_active'])
    primary = np.load(RECORD / 'geometry_scan_arrays.npz', allow_pickle=False)
    validation = np.load(RECORD / 'geometry_closed_modal_dual_validation.npz', allow_pickle=False)
    packet['scan_weak_z'] = primary['parent__Z_empty']
    packet['scan_near_z'] = primary['near_axial_g0.22_r0.04__Z_empty']
    packet['scan_closed_modal_z'] = validation['fine12_Z'][0]
    archived = np.load(RECORD / 'link' / 'rank_spectra.npz', allow_pickle=False)
    budgets = load_csv(OLD / 'evidence' / 'rank_budget.csv')
    design_configs = {}
    direction = np.random.default_rng(2026121206).standard_normal(216)
    packet['direction'] = direction / np.linalg.norm(direction)
    packet['eps'] = 1e-4
    names = ['weak', 'near', 'dual', 'closed_modal']
    for name in names:
        contract = json.loads((RECORD / name / 'contract.json').read_text())
        cfg = contract['geometry_config']
        design_configs[name] = dict(geometry=cfg, fine_n=contract['fine_n'])
        legal = np.load(RECORD / name / 'legal.npz', allow_pickle=False)
        np.testing.assert_array_equal(legal['p4_code'][:30], codes)
        model = window.make_model(name, geometry_config=cfg)
        x = design.material(model, -1).ravel()
        mask = np.repeat(x != 0, 3)
        w = getattr(model, 'gain', geometry.parent.VECTOR_GAIN)
        part = dict(dev=x, b=np.sqrt(w) * model._b, g_support=model._g[:, mask],
                    voxel=model.voxel, beta=model._beta, grid=model.grid.reshape(-1, 3))
        for key in ('z_empty_coarse', 'z_empty_fine', 'z_dev_coarse', 'z_dev_fine'):
            part[key] = legal[key]
        # Historical dual-band open control is the same physical feed at both grid sizes.
        if name == 'dual':
            packet['scan_dual_z'] = legal['z_empty_coarse']
        for anchor, xx in [('empty', x*0), ('development', x)]:
            prefix = f'{name}_{anchor}_p4_k15_r2_l1_s80_'
            for field in ('thermal', 'tol', 'effective', 'maxwell_fd', 'forecast_64'):
                part[anchor+'_'+field] = archived[prefix+field]
            for sign in (-1, 1):
                trial = xx + sign*packet['eps']*packet['direction']
                part[f'{anchor}_fd{sign}'] = model.forward(trial)[0]
            z, jz = model.forward(xx, jac=True)
            np.testing.assert_allclose(z, part['z_dev_coarse' if anchor=='development' else 'z_empty_coarse'],
                                       rtol=1e-10, atol=1e-12)
        packet.update({f'{name}_{key}': item for key,item in part.items()})
        print(name, 'active volume columns', np.count_nonzero(mask), flush=True)
    save_csv(IN/'link_rows.csv', [r for r in budgets if r['fixture'] in names and r['na']=='4'
             and r['k']=='15' and r['snr']=='80' and float(r['loss'])==1 and float(r['ron'])==2])
    (IN/'configs.json').write_text(json.dumps(design_configs, indent=2)+'\n')
    np.savez_compressed(IN/'fields.npz', **packet)


def extract_v7():
    packet = {}
    old = np.load(V7/'reconstruction_maps.npz', allow_pickle=False)
    ii = (old['phase_deg']==0) & np.isin(old['snr_db'], [70, 80])
    for k in old.files:
        if k in ('x','h1_prediction','h2_prediction'):
            packet[k] = old[k][:,ii]
        elif k in ('snr_db','phase_deg'):
            packet[k] = old[k][ii]
        else:
            packet[k] = old[k]
    ids = set(packet['design_ids'])
    controls = [r for r in load_csv(V7/'pareto_echo_vs_logdet.csv')
                if r['id'] in ids or r['load_design']=='fixed_archived_foster']
    spectra = np.load(V7/'pareto_spectra.npz', allow_pickle=False)
    for row in controls:
        for snr in (70,80):
            for kind in ('switch','thermal'):
                key = row['id'] + f'__{kind}_{snr}'
                packet[key] = spectra[key]
    save_csv(IN/'v7_controls.csv',controls)
    table = [r for r in load_csv(V7/'optimal_cavity_3d_scores.csv') if r['design_id'] in ids
             and int(r['snr_db']) in (70,80) and int(r['phase_deg'])==0]
    save_csv(IN/'v7_endpoints.csv',table)
    keep = {r['observation_id']+suffix for r in table for suffix in ('','/h1','/h2')}
    references = [r for r in load_csv(V7/'observations.csv') if r['observation_id'] in keep]
    assert len(references) == len(keep) == 144
    save_csv(IN/'observations.csv', references)
    np.savez_compressed(IN/'holdouts.npz',**packet)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        clock = time.perf_counter(),time.process_time()
        IN.mkdir(exist_ok=True)
        extract_v61()
        extract_v7()
        run = dict(host=platform.platform(), wall_s=time.perf_counter()-clock[0],
                   cpu_s=time.process_time()-clock[1],peak_process_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/
                   (1048576 if sys.platform=='darwin' else 1024),blas_threads=1)
        print(run)
        (IN/'extract_cost.json').write_text(json.dumps(run,indent=2)+'\n')
