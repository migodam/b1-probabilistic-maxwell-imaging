"""Package only online-approved Fresnel code, training measurements and prediction keys."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = ROOT / 'research/port_maxwell_gpu_fresnel_20261207'
FIT = tuple(f for f in range(4000, 7251, 250) if f != 5250)
HELD = (5250, 7500, 7750, 8000)


def unit_calibration():
    return {'calibration_id':'IOP-processed-unit-instrument', 'observation':'iop_processed',
            'geometry':{'radius_m':1.796}, 'conjugate_model':True,
            'by_frequency': {str(f):{'gain_pp':[1,0], 'gain_tp':[1,0]}
                             for f in (*FIT, *HELD)}}


def npz(archive, relative, **fields):
    stream = BytesIO()
    np.savez(stream, **fields)
    archive.writestr(relative, stream.getvalue())


def packet_for_spheres(raw):
    fit, wave = [], []
    prediction = []
    for pol, pol_tag in enumerate(('PP','TP')):
        with (raw / f'TwoSpheres_{pol_tag}.exp').open() as data:
            for line in data:
                row = line.split()
                if not row:
                    continue
                a,p,r = (round(float(v)) for v in row[:3])
                f = round(1000*float(row[3]))
                key = (f,a % 360,p,r % 360,pol)
                if f in FIT and pol == 0:
                    y = complex(float(row[8]),float(row[9]))
                    if y != 0:
                        fit.append(key)
                        wave.append(y)
                if f in HELD or (f in FIT and pol == 1):
                    prediction.append(key)
    return np.asarray(fit), np.asarray(wave), np.asarray(prediction)


def build(out, raw, common, challenge=False):
    out.parent.mkdir(parents=True, exist_ok=True)
    prefix = 'data/iop_processed/'
    calibration = json.loads((common / 'calibration.json').read_text())
    allowed = ('calibration_id','observation','geometry','conjugate_model','by_frequency')
    with ZipFile(out, 'w', compression=ZIP_DEFLATED) as archive:
        for name in ('run.py', 'surface.py', 'surface_cyclic.py'):
            archive.write(HERE / name, name)
        for name in ('fresnel_dbim.py', 'twospheres_calibrate.py', 'twospheres_source_model.py'):
            archive.write(PREVIOUS / 'refine' / name, name)
        archive.writestr(prefix + 'calibration.json', json.dumps({k:calibration[k] for k in allowed}))
        archive.write(common / 'fit_observation.txt', prefix + 'fit_observation.txt')
        targets = ('target-01','target-03') if challenge else ('target-02',)
        for target in targets:
            for suffix in ('fit', 'predict_keys'):
                name = f'{target}_{suffix}.npz'
                archive.write(common / name, prefix + name)
        if not challenge:
            fit, wave, request = packet_for_spheres(raw)
            npz(archive, prefix + 'target-00_fit.npz', keys=fit, waveform=wave)
            npz(archive, prefix + 'target-00_predict_keys.npz', keys=request)
    if not challenge:
        counts = dict(zip(*np.unique(fit[:,0],return_counts=True), strict=True))
        print('TwoSpheres training rows', counts, 'prediction keys', len(request))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    prior = ROOT / '.artifacts/port_maxwell_gpu_fresnel_20261207'
    parser.add_argument('--raw', type=Path, default=prior/'raw')
    parser.add_argument('--common', type=Path, default=prior/'online_verified/iop_processed')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--unit-calibration',type=Path)
    parser.add_argument('--challenge-only',action='store_true')
    args = parser.parse_args()
    if args.unit_calibration:
        args.unit_calibration.write_text(json.dumps(unit_calibration(),indent=2)+'\n')
    build(args.out, args.raw, args.common,args.challenge_only)


if __name__ == '__main__':
    main()
