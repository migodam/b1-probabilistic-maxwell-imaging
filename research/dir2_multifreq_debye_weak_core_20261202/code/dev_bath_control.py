"""DEV-only bath drift intervention on unchanged geometry and host/core material laws."""
from pathlib import Path
import json

import numpy as np

from contract import BATH, C0, F_HZ, RECEIVER_XY, SIDE, SOURCE_XY, view
from fine_forward import FineTM, green
from generate import maps, specimen, spectrum


def run(output):
    rng=np.random.default_rng(202612022)
    rng.integers(2**62,size=2)
    p=[specimen(rng,i,True) for i in range(4)][3]
    wall,shell,_,core=maps(p,96)
    host, weak = spectrum(p['host']), spectrum(p['core'])
    sx,rx,dose,_ = view('half10')
    source_xy,receiver_xy=SOURCE_XY[sx],RECEIVER_XY[rx]
    distance=receiver_xy[:,None,:]-source_xy
    measurements={}
    for name, bath, epsilon_inf in (
        ('nominal', np.full_like(F_HZ,BATH,dtype=complex), BATH.real),
        ('drifting', p['bath'], p['bath_einf']),
    ):
        base = bath[:,None,None]*(1-shell)+host[:,None,None]*shell
        base += (host-epsilon_inf)[:,None,None]*(wall-shell)
        truth=base+weak[:,None,None]*core
        op=FineTM(96,SIDE,F_HZ,source_xy,receiver_xy,bath)
        reference=np.stack([green(2*np.pi*f/C0*np.sqrt(BATH),distance) for f in F_HZ])
        raw=np.stack([green(2*np.pi*f/C0*np.sqrt(b),distance) for b,f in zip(bath,F_HZ,strict=True)])
        direct=raw-reference
        with_core=op.forward(truth)
        without_core=op.forward(base)
        measurements[name]=(with_core+direct,without_core+direct,direct)
    nominal, twin, _ = measurements['nominal']
    actual, actual_twin, direct = measurements['drifting']
    noise = .10*np.sqrt(np.mean(np.abs(nominal)**2,axis=(1,2)))
    normalize=lambda y: float(np.linalg.norm(np.sqrt(2)*y/noise[:,None,None]))
    record={'scope':'same DEV material laws and geometry, unknown bath intervention',
            'view':'half10','nominal_field_d':normalize(nominal-twin),
            'drift_field_d':normalize(actual-actual_twin),
            'drift_total_effect_d':normalize(actual-nominal),
            'drift_direct_d':normalize(direct),
            'drift_core_difference_effect_d':normalize((actual-actual_twin)-(nominal-twin)),
            'relative_full_complex_field':float(np.linalg.norm(actual-nominal)/np.linalg.norm(nominal)),
            'nominal_clean_rms_dosed':(dose*np.sqrt(np.mean(np.abs(nominal)**2,axis=(1,2)))).tolist(),
            'bath_real_range':[float(p['bath'].real.min()),float(p['bath'].real.max())],
            'bath_imag_range':[float(p['bath'].imag.min()),float(p['bath'].imag.max())]}
    output.write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
