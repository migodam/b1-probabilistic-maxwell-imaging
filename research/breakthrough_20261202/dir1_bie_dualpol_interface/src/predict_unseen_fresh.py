"""Predict the shared held-out array with only frozen selections and public port geometry."""

import argparse
import json
from pathlib import Path
from time import sleep, time

import numpy as np

from invert_pixels import predict_selected
from prepare_observations import TASK, directions, load, save
from score_study import POLS, predict_bie
from seal_outputs import BIE_REVISION


def geometry():
    ns,nr=36,72
    st=np.flatnonzero(np.arange(ns)%3==2)
    rt=np.flatnonzero(np.arange(nr)%3==2)
    tx=directions(np.arange(ns)*2*np.pi/ns)[st]
    rx=8*directions(np.arange(nr)*2*np.pi/nr)[rt]
    return st,rt,tx,rx


def predict(root, trace):
    alias=trace.parent.parent.name
    method,mode=trace.parent.name.rsplit('_',1)
    record=json.loads(trace.read_text())
    serial=record.get('selected_audit')
    if serial is None:
        return False
    if method=='bie' and record.get('method_revision')!=BIE_REVISION:
        raise ValueError(f'{alias}/{method}_{mode} uses obsolete spline validation')
    target=root/'held_predictions'/alias/f'{method}_{mode}.npz'
    if target.is_file():
        previous=load(target)
        if previous['selected_audit'].item()!=serial:
            raise ValueError(f'{alias}/{method}_{mode} changed after held prediction')
        return True
    chosen=load(trace.parent/'selected.npz')
    public=load(root/'online_input'/f'{alias}.npz')
    st,rt,tx,rx=geometry()
    k0=public['k0'].item()
    arrays={}
    for pol in POLS:
        if method=='bie':
            values=predict_bie(chosen,k0,tx,rx,pol,'plane',None,1.)
        else:
            values=predict_selected(chosen,k0=k0,source_coordinates=tx,receiver_points=rx,
                                    polarization=pol,source_kind='plane',roi=public['roi'])
        if values.dtype!=np.complex128 or not np.isfinite(values).all():
            raise FloatingPointError(f'Invalid held prediction for {alias}/{method}_{mode}/{pol}')
        arrays[f'prediction_{pol}']=values
    save(target,selected_audit=serial,epoch_utc=time(),tx_indices=st,rx_indices=rt,
         source_coordinates=tx,receiver_points=rx,**arrays)
    print(alias,method,mode,serial,flush=True)
    return True


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--run',type=Path,default=TASK/'run')
    cli.add_argument('--follow',action='store_true')
    args=cli.parse_args()
    root=args.run
    done=set()
    errors={}
    while True:
        dataset=root/'online_predictions'
        ready=sorted(dataset.glob('N*/*/trace.json'))
        for trace in ready:
            if trace in done:
                continue
            try:
                if predict(root,trace):
                    done.add(trace)
                    errors.pop(trace,None)
            except (ValueError,RuntimeError,FloatingPointError,OSError) as error:
                if str(error)!=errors.get(trace):
                    print('error',trace.relative_to(root), str(error),flush=True)
                    errors[trace]=str(error)
        if len(done)==512 or not args.follow or (root/'SEALED_PREDICTIONS_N.json').is_file():
            print(f'{len(done)} unseen prediction files, {len(errors)} errors',flush=True)
            return
        sleep(25)


if __name__=='__main__':
    main()
