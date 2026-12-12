"""Evaluate stored development arrays, weights, contract and signed-axis symmetry."""
from pathlib import Path
import json
import numpy as np
import torch
from model import load

def main():
    here = Path(__file__).resolve().parent
    dest = Path('.artifacts')/here.parent.name/here.name
    checks = {}
    torch.set_num_threads(1)
    with np.load(dest/'validation.npz') as d, torch.inference_mode():
        for arm in ('physics','geometry'):
            op = load(dest/(arm+'.pt'),'cpu')
            x = d['input_physics'][0].astype(np.float64)
            y = op(x)
            assert x.shape==y.shape==(13824,) and y.dtype==np.float64
            assert np.isfinite(y).all() and y.max()<=5.5 and y.min()>=0
            def rotate(x):
                return np.flip(x.reshape(24,24,24).transpose(2,0,1),axis=(0,1)).reshape(-1)
            checks[arm] = dict(
                cpu_gpu_max=float(np.max(np.abs(y-d[arm+'_physics'][0]))),
                cpu_repeat_max=float(np.max(np.abs(op(x)-y))),
                transform_max=float(np.max(np.abs(op(rotate(x))-rotate(y)))),
                air_max=float(np.max(np.abs(op(np.zeros_like(x))))))
            assert max(checks[arm].values())<.0001
    print(json.dumps(checks,indent=2))
    # Replaying the check must preserve the original device audit.
    if not (dest/'check.json').exists():
        (dest/'check.json').write_text(json.dumps(checks,indent=2)+'\n')

if __name__=='__main__':
    main()
