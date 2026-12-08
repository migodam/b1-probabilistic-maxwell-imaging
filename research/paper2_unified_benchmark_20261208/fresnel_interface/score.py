"""Offline complex-wave scoring and continuous-geometry readout after sealing."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parents[2] / 'research/port_maxwell_gpu_fresnel_20261207'
sys.path[:0] = [str(BASELINE / 'refine'), str(BASELINE)]

from run import CASES, CHALLENGE_TARGETS, by_group, write_json
from fresnel_score import score
from fresnel_geometry_score import FRAMES, TARGETS, _inside


LABELS = {'spheres_common':'Two spheres, historical transfer',
          'spheres_unit':'Two spheres, unit instrument transfer',
          'cylinder_fixed':'Cylinder, fixed center height +36.75 mm',
          'cylinder_free':'Cylinder, free center height',
          'two_cubes_two_spheres':'Two cubes, constrained to two spheres',
          'cube_spheres_two_spheres':'Aggregate of spheres, constrained to two spheres'}


def sphere_labels(vault, out):
    blocks = []
    for pol in ('PP','TP'):
        with np.load(vault / f'standard_{pol}.npz', allow_pickle=False) as data:
            keys = data['keys']
            groups = np.full(len(keys), '', dtype='U10')
            for tag, selection in by_group(keys).items():
                groups[selection] = tag
            use = (groups != '') & ~data['saturation']
            blocks.append((keys[use], data['iop_scatter'][use], groups[use]))
    keys, wave, group = (np.concatenate(values) for values in zip(*blocks, strict=True))
    np.savez(out, keys=keys, iop_scatter=wave, group=group)


def model_at(family, shape, points):
    if isinstance(shape, dict):
        x, y, z = (points * 1000).T
        target, variant, epsilon = shape['nominal_target'], shape['variant'], shape['epsilon']
        return 1 + (epsilon-1) * _inside(target,x,y,z,variant)
    if family == 'spheres':
        centers, radii, eps = (np.asarray(x) for x in shape)
        inside = np.linalg.norm(points[:, None, :] - centers, axis=2) <= radii
        return 1 + np.sum(inside * (eps-1), axis=1)
    centre, frame, radius, half_length, eps = shape
    relative = (points - np.asarray(centre)) @ np.asarray(frame).T
    support = (np.linalg.norm(relative[:, :2], axis=1) <= radius) & (abs(relative[:, 2]) <= half_length)
    return 1 + support * (eps-1)


def nominal_references(family, target):
    if target in CHALLENGE_TARGETS.values():
        name = TARGETS[target]
        frame = FRAMES[name]
        return {variant: {'nominal_target':name, 'variant':variant,
                          'epsilon':2.30 if variant == 'catalog_epsilon_2p30' else frame['epsilon']}
                for variant in ('figure', *frame['variants'])}
    if family == 'spheres':
        return {'published_touching_spheres':([[-.025,0,0],[.025,0,0]],[.025,.025],[2.6,2.6])}
    frame_x = [[0,1,0],[0,0,1],[1,0,0]]
    frame_y = [[-1,0,0],[0,0,1],[0,1,0]]
    return {'published_size_fixed_pose_x': ([0,0,.03675],frame_x,.040,.040,3.05),
            'published_size_original_pose_x': ([0,0,0],frame_x,.040,.040,3.05),
            'published_size_fixed_pose_y': ([0,0,.03675],frame_y,.040,.040,3.05)}


def geo_scores(family, shape, tables):
    # Nested Sobol integration of continuous indicator functions in SI units.
    points = (qmc.Sobol(d=3, scramble=True, seed=64928).random_base2(20)-.5)*.320
    predicted = model_at(family, shape, points)
    output = {}
    for name, nominal in tables.items():
        ref = model_at(family, nominal, points)
        resolution = {}
        for power in (18,20):
            n = 2**power
            p, r = predicted[:n], ref[:n]
            pred_support = p >= 1.5
            ref_support = r >= 1.5
            delta = p-r
            ref_chi = r-1
            volume = .320**3/n
            resolution[power] = {
                'material_iou':float((pred_support & ref_support).sum()/(pred_support | ref_support).sum()),
                'contrast_relative_l2':float(np.linalg.norm(delta)/np.linalg.norm(ref_chi)),
                'within_reference_contrast_relative_l2':float(np.linalg.norm(delta[ref_support])/np.linalg.norm(ref_chi)),
                'background_contrast_relative_l2':float(np.linalg.norm(delta[~ref_support])/np.linalg.norm(ref_chi)),
                'predicted_volume_ml':float(pred_support.sum()*volume*1e6),
                'nominal_volume_ml':float(ref_support.sum()*volume*1e6)}
        output[name] = resolution
    return output


def slices(path, case, family, shape, nominal):
    from matplotlib.colors import Normalize
    sys.path.insert(0, str(HERE.parent))
    from ieee_style import axes_in, figure, save_figure, scale_bar, section_image, text_in

    coords = np.linspace(-80, 80, 321)
    u, v = np.meshgrid(coords, coords, indexing='xy')
    norm = Normalize(1,5)
    origin = np.zeros(3) if family == 'spheres' else np.array([0,0,36.75])
    if isinstance(nominal, dict):
        origin = np.asarray(FRAMES[nominal['nominal_target']]['slices_mm'])
    fig = figure(3.48)
    title = TARGETS[CHALLENGE_TARGETS[case]] if case in CHALLENGE_TARGETS else LABELS[case]
    text_in(fig, .17, 3.23, title, fontsize=9.5, weight='bold')
    text_in(fig, .17, 2.16, 'Nominal reference', va='center')
    method = 'Continuous interface\n(two-sphere prior)' if case in CHALLENGE_TARGETS else 'Continuous interface'
    text_in(fig, .17, .94, method, va='center')
    for normal in range(3):
        first, second = [j for j in range(3) if j != normal]
        points = np.tile(origin,(u.size,1))
        points[:,first] += u.ravel()
        points[:,second] += v.ravel()
        extent = (coords[0]+origin[first],coords[-1]+origin[first],coords[0]+origin[second],coords[-1]+origin[second])
        left = 1.72 + normal * 1.38
        text_in(fig, left+.55, 2.94, ('$yz$','$xz$','$xy$')[normal], ha='center')
        reference = model_at(family, nominal, points*1e-3).reshape(u.shape)
        for i, x in enumerate((nominal, shape)):
            grid = model_at(family, x, points*1e-3).reshape(u.shape)
            ax = axes_in(fig,left,1.61-i*1.22,1.10,1.10)
            image = section_image(ax,grid,norm,extent,reference>1.5 if i else None)
            if i == normal == 0:
                scale_bar(ax,.25,'40 mm')
    key = fig.colorbar(image,cax=axes_in(fig,6.24,.54,.10,2.03),extend='max', ticks=(1,2,3,4,5))
    key.set_label(r'$\mathrm{Re}(\varepsilon_r)$',labelpad=4.)
    key.outline.set_linewidth(.55)
    save_figure(fig,path,title+' orthogonal sections')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sealed',type=Path,required=True)
    parser.add_argument('--online',type=Path,required=True)
    parser.add_argument('--vault',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--case',choices=CASES,nargs='+',default=['spheres_common','cylinder_free','cylinder_fixed'])
    args = parser.parse_args()
    inputs = []
    for case in args.case:
        folder = args.sealed / case
        receipt = json.loads((folder/'SEALED.json').read_text())
        if receipt['case'] != case or not receipt['budget_completed'] or receipt['observation'] != 'iop_processed':
            raise ValueError('Missing expected completed selection and prediction receipt')
        target = CHALLENGE_TARGETS.get(case,'target-00' if receipt['family'] == 'spheres' else 'target-02')
        if receipt.get('acquisition_target', target) != target:
            raise ValueError('Sealed acquisition target differs from the requested case')
        design = args.online / f'{target}_predict_keys.npz'
        predictions = folder/'predictions.npz'
        control = folder/'finite_dipole_predictions.npz'
        with np.load(design, allow_pickle=False) as requested:
            keys = requested['keys']
        for name in (predictions, control) if control.exists() else (predictions,):
            with np.load(name, allow_pickle=False) as prediction:
                if (not np.array_equal(prediction['keys'], keys) or
                        prediction['waveform'].shape != (len(keys),) or
                        not np.all(np.isfinite(prediction['waveform']))):
                    raise ValueError(f'Broken prediction seal for {case}')
        inputs.append((case, receipt, target, design, predictions, control))
    args.out.mkdir(parents=True, exist_ok=True)
    if any(row[2]=='target-00' for row in inputs):
        sphere_labels(args.vault, args.out/'target-00_offline_held.npz')
    results = []
    for case, receipt, target, design, predictions, control in inputs:
        held = ((args.out if target == 'target-00' else args.vault) /
                ('target-00_offline_held.npz' if target == 'target-00' else f'{target}_held.npz'))
        result = {'case':case, 'label':LABELS[case], 'receipt':receipt,
                  'held':score(design,predictions,held,'iop_scatter',None)}
        if control.exists():
            result['fixed_material_finite_dipole_incident_held'] = score(design,control,held,'iop_scatter',None)
        refs = nominal_references(receipt['family'],target)
        result['geometry'] = geo_scores(receipt['family'],receipt['shape_SI'],refs)
        slices(args.out/f'{case}_orthogonal_sections',case,receipt['family'],receipt['shape_SI'],next(iter(refs.values())))
        results.append(result)
    write_json(args.out/'scorecard.json', results)


if __name__ == '__main__':
    main()
