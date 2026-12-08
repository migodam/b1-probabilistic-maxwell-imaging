"""Calibrate a raw-view sensitivity from archived empty-field columns of distinct objects."""
import argparse
import json
from pathlib import Path

import numpy as np

from fresnel_dbim import FIT_MHZ, HELD_MHZ, _basis, transverse_dyadic, wave_number

ARCHIVES = ('TwoCubes', 'CubeSpheres')
RADIUS = 1.796


def stage(raw, output):
    keys, empty, sessions = [], [], []
    for session, archive in enumerate(ARCHIVES):
        for pol, suffix in enumerate(('PP','TP')):
            with (raw/f'{archive}_{suffix}.exp').open() as stream:
                for line in stream:
                    columns = line.split()
                    if not columns:
                        continue
                    az, theta, receive = (int(round(float(x))) for x in columns[:3])
                    f = round(1000*float(columns[3]))
                    if f in (*FIT_MHZ,*HELD_MHZ):
                        keys.append((f,az % 360,theta,receive % 360,pol))
                        empty.append(complex(float(columns[4]),float(columns[5])))
                        sessions.append(session)
    np.savez(output, keys=np.asarray(keys), incident=np.asarray(empty), session=np.asarray(sessions))


def incident_prediction(keys, f, model):
    u, pp, tp = _basis(keys[:,1], keys[:,2])
    v, rec, _ = _basis(keys[:,3], np.full(len(keys),90))
    polarization = np.where(keys[:,4,None] == 0, pp, tp)
    k = wave_number(f)
    if model == 'plane':
        return np.sum(polarization*rec,axis=1)*np.exp(-1j*k*RADIUS*np.sum(u*v,axis=1))
    d = RADIUS * (v-u)
    distance = np.linalg.norm(d,axis=1)
    unit = d/distance[:,None]
    pole_projection = unit*np.sum(unit*polarization,axis=1)[:,None]
    near = (1j*k/distance-distance**-2)[:,None]
    field = np.exp(1j*k*distance)/(4*np.pi*distance)
    response = field[:,None]*(k*k*(polarization-pole_projection)+near*(polarization-3*pole_projection))
    return np.sum(response*rec,axis=1)/transverse_dyadic(RADIUS,k)


def read(packet, out):
    with np.load(packet,allow_pickle=False) as data:
        if set(data.files) != {'keys','incident','session'}:
            raise ValueError('Empty calibration packet may contain only keys, incident channels and session IDs')
        keys, observed, session = (data[name] for name in ('keys','incident','session'))
    result = {'calibration_id':'blank-TwoCubes-CubeSpheres-normalized-direct-raw',
              'observation':'raw_difference','conjugate_model':True,
              'geometry':{'tx_az_offset_deg':0,'rx_az_offset_deg':0,'radius_m':RADIUS,'tx_mode':'plane'},
              'by_frequency':{}}
    diagnostics = {}
    for f in sorted((*FIT_MHZ,*HELD_MHZ)):
        use = keys[:,0] == f
        k, y, sess = keys[use], observed[use], session[use]
        angle = abs((k[:,3]-k[:,1]) % 360-180)
        theta = abs(k[:,2]-90)
        pp, tp = (k[:,4] == i for i in (0,1))
        diagnostics[f] = {}
        for model, window in (('dipole',10), ('dipole',20), ('plane',10)):
            # Equator only for the primary calibration. Angles at ±15° are an independent
            # angular extrapolation check. The second empty acquisition is a session check.
            valid = (angle <= window) & (theta == 0)
            base = k.copy()
            base[:,4] = 0
            design = incident_prediction(base,f,model).conj()
            fit = valid & pp
            gain = np.vdot(design[fit],y[fit])/np.vdot(design[fit],design[fit])
            fit_tp = valid & tp
            leakage = np.vdot(design[fit_tp],y[fit_tp])/np.vdot(design[fit_tp],design[fit_tp])
            session_gain = [np.vdot(design[fit & (sess == i)],y[fit & (sess == i)]) /
                            np.vdot(design[fit & (sess == i)],design[fit & (sess == i)])
                            for i in range(len(ARCHIVES))]
            angular_check = (angle <= window) & (theta == 15) & pp
            def error(prediction, group):
                return float(np.linalg.norm((prediction-y)[group])/np.linalg.norm(y[group]))
            def pair(z):
                return [float(z.real),float(z.imag)]
            diagnostics[f][f'{model}_{window}deg'] = {
                'gain_pp':pair(gain),'tp_cross_leak':pair(leakage),'gain_pp_by_empty_session':[pair(z) for z in session_gain],
                'co_polar_rows':int(fit.sum()),'cross_polar_null_rows':int(fit_tp.sum()),
                'co_polar_fit_rel_l2':error(gain*design,fit),
                'co_polar_angular_transfer_rel_l2':error(gain*design,angular_check),
                'co_polar_session_transfer_rel_l2':error(session_gain[0]*design,fit & (sess==1)),
                'cross_polar_null_fit_rel_l2':error(leakage*design,fit_tp)}
            if model == 'dipole' and window == 10:
                result['by_frequency'][str(f)] = {'gain_pp':pair(gain),'gain_tp':pair(gain),
                                                   'leak_tp_from_pp':pair(leakage),'fit_weight':1.}
    out.mkdir(exist_ok=True,parents=True)
    (out/'calibration.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (out/'blank_diagnostics.json').write_text(json.dumps({
        'empty_archives':ARCHIVES,'model':'point dipole, incident electric field normalized at scanner origin',
        'dominant_incidence_for_target_solve':'plane', 'assumption':'same direct gain for PP and TP, PP leakage from null',
        'calibration_suitable_for':'raw_difference sensitivity only',
        'by_frequency':diagnostics},indent=2,allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest='command',required=True)
    staging = command.add_parser('stage')
    staging.add_argument('raw',type=Path)
    staging.add_argument('output',type=Path)
    calibrating = command.add_parser('fit')
    calibrating.add_argument('packet',type=Path)
    calibrating.add_argument('out',type=Path)
    args = parser.parse_args()
    if args.command == 'stage':
        stage(args.raw,args.output)
    else:
        read(args.packet,args.out)


if __name__ == '__main__':
    main()
