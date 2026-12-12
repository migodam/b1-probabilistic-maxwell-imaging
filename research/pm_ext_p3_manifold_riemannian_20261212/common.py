"""Paths, inputs and original outer-fold choices. No access to references."""
from pathlib import Path
import os, sys, json
for x in ['VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[x]='1'
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
B=D.parent/'port_maxwell_highres_3d_benchmark_20261211'
H=Path(os.environ.get('P3_INPUT',ROOT/'.artifacts'/B.name)).resolve()
O=Path(os.environ.get('P3_OUTPUT',ROOT/'.artifacts'/D.name)).resolve()
E=Path(os.environ.get('P3_TABLES',D/'evidence')).resolve()
sys.path.insert(0,str(B))
import numpy as np
import contract as c
from stages import _sign_candidates, _canonical
CASES=[('hollow_cube',80)]+[(t,70) for t in c.TARGETS]
V='vvna_passive_cov'
P='pm_one_stage'
def load(f):
    with np.load(f,allow_pickle=False) as data: return dict(data)
def inputs(t,k):
    cfg=load(H/'legal'/'design.npz')
    data=load(H/'legal'/f'{t}.npz')
    return cfg['background_s'],cfg['gamma'],data[f'coded_{k}'],float(data[f'coded_sigma_{k}'])
def choices(t,k):
    sel=json.loads((H/'network_selection.json').read_text())
    out=[]
    for i,f in enumerate(c.FIT_FREQS):
        fold=sel[f'{t}/{k}/{f:.2f}']
        assert set(fold['other_targets'])==set(c.TARGETS)-{t}
        files=[H/'network_cv'/f'{u}_{k}_{i}.json' for u in fold['other_targets']]
        if all(p.exists() for p in files):
            cv=[json.loads(p.read_text()) for p in files]
            risks=np.asarray([item['cv_sse'] for item in cv])
            assert all(np.asarray(item['cv_fold_sse']).shape==(24,3) for item in cv)
            risk=np.mean(risks/np.maximum(risks.min(axis=1)[:,None],1e-30),axis=0)
            assert np.allclose(risk,fold['mean_scaled_deviance'])
            assert cv[0]['lambdas'][np.argmin(risk)]==fold['lambda']
        out.append(fold['lambda'])
    return out
def original(t,k):
    return load(H/'stage1'/f'{t}_{k}_passive.npz')
def apply(S,d):
    return d[...,None,:]*S*d[...,:,None]
def oldpath(t,k,method):
    return H/'predictions'/f'{t}_{k}_{method}.npz'
def mask(d):
    return ','.join(map(str,np.where(d<0)[0])) or 'none'
