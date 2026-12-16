"""B1 uses exposed ports only. Do not import previous runners, which create their own caches."""
from pathlib import Path
import os, sys, hashlib, json, csv, time, resource
for key in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import scipy.linalg as la
from itertools import product
from functools import lru_cache

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
R=HERE.parent
OLD=R/'paper_b_observability_p0p1_validation_20261216'
PRE=R/'paper_b_pltcm_robust_design_20261213'
ABS=R/'paper_b_absolute_spectrum_20261216'
SRC=OLD/'src'/'tap_tcm_hardware_codesign_flagship_20261213'
OUT=ROOT/'.artifacts'/HERE.name/'b'
RAW=OUT.parents[1]/ABS.name
HIST=OUT.parents[1]/OLD.name/'spectra'
DATA=HERE/'data'
LOG=HERE/'logs'
FIG=HERE/'figures'
for p in (OUT,DATA,LOG,FIG):p.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(OUT/'mpl')
SOLVERS=('RWG','P7')
LAYOUTS=('S1','S2')
TONES=(2700,3000,3150,3500)
TAUS=(.5,.75,.9,1.,1.1,1.25,1.5,2.)
MODES=('known','removed','soft')
MULT={'known':-1,'removed':0,'soft':3}
FAMILIES=('original','plan','history','shared','limit4')
SCENES=(('empty','known'),('sphere','known'),('sphere','removed'),('sphere','soft'))
SIG=4e-4
AMP=.1*np.sqrt(512.)
K=20
EPS=1e-6
def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def csvrows(path):
    with open(path,encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
    rows=list(rows)
    assert rows,name
    with (DATA/('B_'+name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def digest(b):
    return hashlib.blake2b(b,digest_size=16).hexdigest()
def relative(a,b):
    return la.norm(a-b)/max(la.norm(b),1e-30)
def em(s,n,f):
    return RAW/'em'/f'{s}_{n}_{f}.npz'
def dg(n,f,bg):
    return RAW/'fem'/'dg'/f'{n}_RWG_{f}_{bg}.npz'
def planid(fam,solver):
    return {'original':'locked_original','plan':'locked_plan','history':solver+'_history',
            'shared':'Shared_RWG_A6_A7_'+solver,'limit4':'Limit4_'+solver}[fam]
def certpaths(solver,bg,mode):
    paths={'absolute':RAW/'bounds'/f'{solver}_{bg}_{mode}.npz'}
    if solver=='RWG':
        paths['validation']=HIST/f'RWG_{bg}_bound'/f'ridge_{MULT[mode]}.npz'
        if bg=='sphere':
            paths['design']=PRE/'data'/'joint'/f'ridge_{MULT[mode]}.npz'
        if bg=='empty':
            paths['mixture']=HIST/'RWG_empty_bound'/'mixture.npz'
    return paths
def paths():
    for s,n,f in product(SOLVERS,LAYOUTS,TONES):
        yield em(s,n,f)
        if s=='RWG':
            for b in ('empty','sphere'):yield dg(n,f,b)
    for s in SOLVERS:
        for b,m in SCENES:yield from certpaths(s,b,m).values()
    for n,g in product(LAYOUTS,('original','plan')):yield HIST/f'RWG_{n}_{g}.npz'
    for filename in ('observations','achieved','strict','bounds','schedule','rank_check','trace_check','effects','echo_check'):
        yield ABS/'data'/(filename+'.csv')
    for filename in ('all_bounds','previous_schedule','metrics'):
        yield OLD/'data'/(filename+'.csv')
    yield PRE/'data/joint/witness.csv'
    yield OLD/'locked/designs.json'
    yield SRC/'data/frozen_layout.json'
    for s,g in product(SOLVERS,FAMILIES[2:]):yield RAW/'plans'/(planid(g,s)+'.json')
    for root,names in [
        (ABS,['verify_study','certify','core','motion_ie','compare','quadratic','integral','fem/outer']),
        (OLD,['certificates','spectra','study','em/em_mesh','em/em_base','src/'+PRE.name+'/joint_bound']),
        (PRE,['joint_bound']), (SRC,['design','hardware','kernel/engine'])]:
        for name in names:yield root/(name+'.py')
def inventory(create=False):
    fixed={r['file']:r for r in csvrows(DATA/'input_manifest.csv')}
    items=[]
    for p in sorted(set(paths())):
        data=p.read_bytes()
        r=dict(file=p.relative_to(ROOT).as_posix(),bytes=str(len(data)),blake2b_128=digest(data))
        if r['file'] in fixed:assert fixed[r['file']]==r,r['file']
        items.append(r)
    if create:
        if (DATA/'B_inputs.csv').exists():raise FileExistsError("B_inputs.csv is already frozen")
        write('inputs',items)
    assert items==csvrows(DATA/'B_inputs.csv')
    obs=[r for r in csvrows(ABS/'data/observations.csv') if len(r['observation_id'].split('/'))==6 and r['observation_id'].split('/')[2] in SOLVERS]
    idx={r['observation_id']:r for r in obs}
    frozen={r['observation_id']:r for r in csvrows(DATA/'observations.csv') if r['part']=='B1'}
    assert len(obs)==len(idx)==len(frozen)==48
    for s,n,f,bg in product(SOLVERS,LAYOUTS,TONES,('empty','sphere','sphere16')):
        oid='pb_reference_'+('empty' if bg=='empty' else 'sphere')
        key=f'{oid}/{n}/{s}/{f}/{bg}/ports'
        row=idx[key]
        assert row['object_id']==oid and row['dataset']=='pb_absolute_20261216'
        assert row['path']==frozen[key]['path']==em(s,n,f).relative_to(ROOT).as_posix()
    if create:write('observations',obs)
    assert csvrows(DATA/'B_observations.csv')==obs
    print('B1 verified',len(obs),'observation IDs;',len(items),'source files;',sum(int(r['bytes']) for r in items),'bytes',flush=True)
if __name__=='__main__':inventory('--freeze' in sys.argv)
