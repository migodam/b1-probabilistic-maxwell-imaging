"""Enumerate the closed-cavity evidence explicitly and check the released dependency set."""
from pathlib import Path
from zipfile import ZipFile
import csv,json,re
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
U=HERE.parent
R=U/'cavity_refine'
J=ROOT/'.artifacts'/U.name
G=J/HERE.name
MODS='attribution check choose develop double figures forecast grade manifest metric nominal online prior_replay response runtime tables verify weak weak_attribution'.split()
DOCS='FREEZE_ZH HANDOFF_ZH PLAN_ZH REPORT_ZH TABLES_ZH THEORY_ZH'.split()
JSON='LOCK development manufactured post_seal precision repeated summary verification weak_time'.split()
ART='paired modes coarse sections'.split()
NROW=dict(components=198,deltas=66,development=56,guidance=36,inputs=18,material_split=66,precision=36,
          projection=36,quadratics=588,scores=36,selection=6,signed=132,stages=36,trajectory=694,
          visibility=6,weak_components=72,weak_norms=24)
LOG='attribution check develop double forecast grade online prior_replay verify weak weak_attribution'.split()
EVIDENCE=['materials.json','bare.json','seal.json']+[k+'.npz' for k in
          'materials bare nominal predictions double tangent weak'.split()]+[k+'.log' for k in LOG]
SOURCE=['manifest.txt','PACKAGE_FILES.csv','EXTERNAL_INPUTS.csv']+[
    k+'.'+suffix for suffix,keys in [('py',MODS),('md',DOCS),('json',JSON),('csv',NROW),('png',ART),('pdf',ART)] for k in keys]
def rows(name):
    with (HERE/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def write(name,items):
    with (HERE/name).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['role','path'])
        for role,path in items:
            assert path.is_file() and not path.is_symlink()
            w.writerow([role,path.relative_to(ROOT)])
def dependency():
    high="port_maxwell_highq_parasitic_20261209"
    operators={high:("geometry","score_window","window"),
               "port_maxwell_parasitic_ceiling_break_20261209":("acquire","design","evaluate","fit","forward","inverse","network"),
               "port_maxwell_vector_20261206":("pilot_yee","pilot_vec_cavity")}
    inputs=[("shared",U/"implicit.py"),("shared",U/"cavity"/"engine.py")]
    inputs += [("shared",ROOT/"research"/d/(sub+".py")) for d,names in operators.items() for sub in names]
    package=ROOT/".artifacts"/high/"closed_modal"
    inputs += [("physics_contract",package/"contract.json"),("legal_measurements",package/"legal.npz"),
               ("post_bare_design_then_post_seal_score",package/"sealed.npz")]
    inputs+= [('shared',R/(k+'.py')) for k in ('common','detail','reconstruct','formal')]
    inputs+= [('independent_dev',J/'cavity_refine'/'independent'/f'{key}_{i:02}.npz') for key in ('dev','fresh') for i in range(4)]
    inputs+= [('optional_history',J/'cavity_refine'/'direct'/k) for k in ('seal.json','predictions.npz')]
    write('EXTERNAL_INPUTS.csv',inputs)
    return len(inputs)
def check():
    lock=json.loads((HERE/'LOCK.json').read_text())
    seal=json.loads((G/'seal.json').read_text())
    assert seal['prediction_seal'] and seal['lock']==lock
    assert (lock['created_utc_s']<seal['at_epoch_s']<seal['bare_at_epoch_s']<seal['forecast_at_epoch_s']
            <json.loads((HERE/'summary.json').read_text())['score_epoch_s'])
    assert [(r['object_id'],r['arm']) for r in seal['rows']]==[(o,a) for o,s in zip(seal['ids'],lock['schedule']) for a in s]
    assert all(r['eligible'] and r['selected_s']<=180 and r['charged_s']<=210 for r in seal['rows'])
    evidence=sorted(EVIDENCE+[f'{obj}_{a}.npz' for obj in seal['ids'] for a in seal['arms']])
    assert len(evidence)==len(set(evidence))==57
    assert len(SOURCE)==len(set(SOURCE))
    assert set(evidence)=={p.name for p in G.iterdir() if not p.name.startswith('.')}
    for f in evidence:
        p=G/f
        assert p.is_file() and not p.is_symlink()
        if f.endswith('.npz'):
            with ZipFile(p) as z:assert z.testzip() is None
            with np.load(p,allow_pickle=False) as n:
                for key in n.files:
                    a=n[key]
                    assert a.dtype.kind in 'US' or np.isfinite(a).all()
                if f.startswith('pmpc'):
                    assert n['x'].size==216 and n['u'].size==1728
                    tr,qp,record,info=json.loads(str(n['trace_json']))
                    assert len(tr)==record['probes'] and all(not q['late'] for q in tr)
                if f=='predictions.npz':
                    for k,d in [('u',(12,12,12)),('x',(6,6,6)),('h1',(2,4)),('h2',(8,4,4))]:
                        assert n[k].shape==(6,6,*d)
        if f.endswith('.log') or f.endswith('.json'):
            assert not re.search('token|credential|private.key|/Volumes/|/Users/|password',p.read_text(),re.I)
    with (HERE/'manifest.txt').open('w') as file:
        for name in evidence:file.write(name+'\n')
    for name in MODS:
        src=HERE/(name+'.py')
        compile(src.read_text(),src.name,'exec')
    for name,num in NROW.items():
        assert len(rows(name))==num,(name,num,len(rows(name)))
    for name in JSON:json.loads((HERE/(name+'.json')).read_text())
    deps=dependency()
    (HERE/'PACKAGE_FILES.csv').touch()
    write('PACKAGE_FILES.csv',[('evidence',G/k) for k in evidence]+[('source',HERE/k) for k in sorted(SOURCE)])
    for name in DOCS:
        for link in re.findall(r'\]\(([^)]+)\)',(HERE/(name+'.md')).read_text()):
            if link.startswith('https://'):continue
            assert (HERE/link).exists(),(name,link)
    print('Checked',len(evidence),'evidence',len(SOURCE),'sources',deps,'external dependencies')
    print('Bytes',sum((G/x).stat().st_size for x in evidence),sum((HERE/x).stat().st_size for x in SOURCE))
if __name__=='__main__':check()
