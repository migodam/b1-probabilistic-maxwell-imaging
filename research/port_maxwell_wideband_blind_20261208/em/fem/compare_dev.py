"""Compare gated raw-wave arrays on the identical port geometry, state, frequency and tuner."""
import argparse
import json
from pathlib import Path
import numpy as np
from blind_models import select_array,make_array,upper_indices,SIGMA
from pec_vie import gate

def compare(a_path,b_path,gap=.04,block="T100"):
    arr=select_array(make_array(gap),block)
    with np.load(a_path) as a, np.load(b_path) as b:
        def field(x):
            return x['waves'] if 'waves' in x else x['full']
        wf,wref=field(a),field(b)
        if wf.shape!=wref.shape: raise ValueError("wave arrays do not have equal port/state shape")
        background_error=float(np.linalg.norm(a['z']-b['z']))
        if background_error>1e-8*max(1,np.linalg.norm(b['z'])):
            raise ValueError(f'background mismatch {background_error:.6g}; check geometry, tuner, frequency and port order')
        out=dict(candidate=str(a_path),reference=str(b_path),z_background_difference=background_error,
                 dz_relative=float(np.linalg.norm(a['dz']-b['dz'])/np.linalg.norm(b['dz'])),rows=[])
        for which in (('cross',) if block in ('H1','H2') else ('co','cross')):
            ii=upper_indices(arr,block,group=which)
            for k in range(len(wf)):
                out['rows'].append(dict(load=k,group=which,**gate(wf[k]-wref[k],a['drop_feedback'][k]-wf[k],ii,SIGMA)))
        return out
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('candidate',type=Path);p.add_argument('reference',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--block',default='T100')
    p.add_argument('--gap',type=float,default=.04)
    args=p.parse_args()
    val=compare(args.candidate,args.reference,args.gap,args.block)
    if args.out: args.out.write_text(json.dumps(val,indent=2)+'\n')
    print(json.dumps(val))
