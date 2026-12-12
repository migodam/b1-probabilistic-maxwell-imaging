"""Serialize sealed arrays into a self-contained, offline slice viewer."""
import base64,json
import numpy as np
from b_model import FREQ,HERE,RUN,CASES,TAU,EPS0

def packed(v):
    return base64.b64encode(np.ascontiguousarray(v,dtype='<f4').tobytes()).decode('ascii')

def data():
    assert all(json.loads((base/'sealed.json').read_text())['complete'] for base in (RUN,RUN/'extra'))
    out={}
    for c in CASES:
        with np.load(RUN/'vault'/f'{c}.npz') as vault:
            info={'truth':packed(vault['theta24'])}
        for prefix,base in [('a',RUN),('b',RUN/'extra')]:
            for m in ('const','ind','debye'):
                with np.load(base/'predictions'/f'{c}_{m}.npz') as z:
                    v=z['eps']
                    info[prefix+m]=packed(z['theta'] if m=='debye' else np.stack([v.real,v.imag]))
        out[c]=info
    return json.dumps(dict(samples=out,frequencies=FREQ,eps0=EPS0,tau=TAU),separators=(',',':'))

if __name__=='__main__':
    text=(HERE/'viewer.template').read_text()
    (HERE/'viewer.html').write_text(text.replace('P8_ARRAYS',data()))

