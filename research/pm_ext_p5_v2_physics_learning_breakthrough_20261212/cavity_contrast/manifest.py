"""Explicit release file list, dependency graph, arithmetic and archive checks."""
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
MODS='attribution choose confirm develop double figures forecast freeze grade hardware history manifest nominal online provenance readback register runtime solver tables tolerance verify'.split()
DOCS='CLAIM_ZH FREEZE_ZH HANDOFF_ZH PLAN_ZH REPORT_ZH TABLES_ZH THEORY_ZH'.split()
JSON='LOCK development hardware post_seal precision summary verification'.split()
ART='paired hardware coarse sections_replay sections_new'.split()
NROW=dict(components=432,deltas=144,derivative=8,development=56,finite=12,fit_split=288,guidance=72,
          generator=6,hardware=12,history=18,material_split=144,observations=36,precision=72,
          scores=72,selection=6,signed=288,stages=72,training_waves=72)
LOG='attribution confirm develop double forecast grade hardware history nominal online provenance verify'.split()
EVIDENCE=['materials.json','bare.json','seal.json','confirmation/legal.npz','confirmation/sealed.npz',
          'confirmation/acquisition.json']+[k+'.npz' for k in
          'materials bare nominal predictions double tangent hardware'.split()]+[k+'.log' for k in LOG]
SOURCE=['manifest.txt','PACKAGE_FILES.csv','EXTERNAL_INPUTS.csv','trajectory.csv','quadratics.csv']+[
    k+'.'+suffix for suffix,keys in [('py',MODS),('md',DOCS),('json',JSON),('csv',NROW),('png',ART),('pdf',ART)] for k in keys]
FACTOR_MODS='run forecast score double check plot tables'.split()
FACTOR_DOCS='FREEZE_ZH REPORT_ZH TABLES_ZH'.split()
FACTOR_NROW=dict(contrasts=96,interaction=12,guidance=12,precision=12,quadratics=194,
                 scores=12,separation=144,trajectory=249)
FACTOR_SRC=['manifest.txt','PACKAGE_FILES.csv','precision.json','summary.json']+[
    k+'.'+suffix for suffix,keys in [('py',FACTOR_MODS),('md',FACTOR_DOCS),('csv',FACTOR_NROW),
        ('png',['sections','interaction']),('pdf',['sections','interaction'])] for k in keys]
FACTOR_DATA=['materials.json','bare.json','seal.json','materials.npz','bare.npz','predictions.npz','double.npz']+[
    k+'.log' for k in ('run','forecast','score','double','check')]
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
    inputs=[("shared",U/"implicit.py"),("shared",U/"cavity"/"engine.py"),("shared",U/"cavity_response"/"metric.py")]
    inputs += [("shared",ROOT/"research"/d/(sub+".py")) for d,names in operators.items() for sub in names]
    package=ROOT/".artifacts"/high/"closed_modal"
    inputs += [("physics_contract",package/"contract.json"),("legal_measurements",package/"legal.npz"),
               ("post_bare_design_then_post_seal_score",package/"sealed.npz")]
    inputs+= [('shared',R/(k+'.py')) for k in ('common','detail','reconstruct','formal','develop_inputs')]
    inputs+= [('independent_dev',J/'cavity_refine'/'independent'/f'{key}_{i:02}.npz') for key in ('dev','fresh') for i in range(4)]
    inputs+= [('optional_history',J/'cavity_response'/k) for k in ('seal.json','predictions.npz')]
    write('EXTERNAL_INPUTS.csv',inputs)
    return len(inputs)
def check():
    lock=json.loads((HERE/'LOCK.json').read_text())
    seal=json.loads((G/'seal.json').read_text())
    gen=json.loads((G/'confirmation'/'acquisition.json').read_text())
    assert seal['prediction_seal'] and seal['lock']==lock and gen['count']==6
    assert [r['seed'] for r in gen['rows']]==lock['seeds']
    assert (json.loads((HERE/'development.json').read_text())['epoch_s']<lock['created_utc_s']<gen['at_epoch_s']
            <seal['at_epoch_s']<seal['bare_at_epoch_s']<seal['forecast_at_epoch_s']
            <json.loads((HERE/'summary.json').read_text())['score_epoch_s'])
    assert [(r['object_id'],r['arm']) for r in seal['rows']]==[(o,a) for o,s in zip(seal['ids'],lock['schedule']) for a in s]
    assert len(seal['rows'])==72
    assert all((r['charged_s']<=210 and r['selected_s']<=180 and r['kkt_detail']<=1e-5 and r['mean_error']<1.e-9)==r['eligible'] for r in seal['rows'])
    evidence=sorted(EVIDENCE+[f'{obj}_{a}.npz' for obj in seal['ids'] for a in seal['arms']])
    assert len(evidence)==len(set(evidence))==97
    assert len(SOURCE)==len(set(SOURCE))
    assert set(evidence)=={str(p.relative_to(G)) for d in (G,G/'confirmation') for p in d.iterdir()
                           if p.is_file() and not p.name.startswith('.')}
    aux=json.loads((G/'factor'/'seal.json').read_text())
    extra=json.loads((HERE/'factor'/'summary.json').read_text())
    assert aux['prediction_seal'] and aux['ids']==seal['ids']
    assert aux['choice']==['D',8.,1.,False] and len(aux['rows'])==12
    assert (json.loads((HERE/'summary.json').read_text())['score_epoch_s']<aux['material_epoch_s']<
            aux['bare_epoch_s']<aux['forecast_epoch_s']<extra['at_epoch_s'])
    assert all(r['arm']=='L' and r['eligible'] and r['charged_s']<=210. and r['selected_s']<=180. for r in aux['rows'])
    ext=sorted(FACTOR_DATA+[f'{obj}_L.npz' for obj in seal['ids']])
    assert len(ext)==len(set(ext))==24
    assert set(ext)=={p.name for p in (G/'factor').iterdir() if p.is_file() and not p.name.startswith('.')}
    for name,n in FACTOR_NROW.items():assert len(rows('factor/'+name))==n
    assert all(q['same_sign']=='True' for q in rows('factor/separation'))
    (HERE/'factor'/'manifest.txt').write_text(''.join(k+'\n' for k in ext))
    (HERE/'factor'/'PACKAGE_FILES.csv').touch()
    write('factor/PACKAGE_FILES.csv',[('evidence',G/'factor'/k) for k in ext]+[
        ('source',HERE/'factor'/k) for k in sorted(FACTOR_SRC)])
    evidence.extend('factor/'+k for k in ext)
    src_list=SOURCE+['factor/'+k for k in FACTOR_SRC]
    for f in evidence:
        p=G/f
        assert p.is_file() and not p.is_symlink()
        if f.endswith('.npz'):
            with ZipFile(p) as z:assert z.testzip() is None
            with np.load(p,allow_pickle=False) as n:
                for key in n.files:
                    a=n[key]
                    assert a.dtype.kind in 'US' or np.isfinite(a).all()
                if p.name.startswith(('pmpc','p5cc')):
                    assert n['x'].size==216 and n['u'].size==1728
                    tr,qp,record,info=json.loads(str(n['trace_json']))
                    assert len(tr)==record['probes']==len(n['waves'])
                if p.name=='predictions.npz':
                    for k,d in [('u',(12,12,12)),('x',(6,6,6)),('h1',(2,4)),('h2',(8,4,4))]:
                        assert n[k].shape==((12,6,*d) if f==p.name else (12,*d))
        if f.endswith('.log') or f.endswith('.json'):
            assert not re.search('token|credential|private.key|/Volumes/|/Users/|password',p.read_text(),re.I)
    with (HERE/'manifest.txt').open('w') as file:
        for name in evidence:file.write(name+'\n')
    for name in MODS+['factor/'+k for k in FACTOR_MODS]:
        src=HERE/(name+'.py')
        compile(src.read_text(),src.name,'exec')
    for name,num in NROW.items():
        assert len(rows(name))==num,(name,num,len(rows(name)))
    totals=json.loads((HERE/'verification.json').read_text())['totals']
    assert len(rows('trajectory'))==totals['probes']
    assert len(rows('quadratics'))==totals['quadratics']
    assert len(set(r['observation_id'] for r in rows('observations')))==36
    for name in JSON:json.loads((HERE/(name+'.json')).read_text())
    deps=dependency()
    (HERE/'PACKAGE_FILES.csv').touch()
    write('PACKAGE_FILES.csv',[('evidence',G/k) for k in evidence]+[('source',HERE/k) for k in sorted(src_list)])
    assert len(src_list)==len(set(src_list))
    assert set(src_list)=={str(p.relative_to(HERE)) for sub in (HERE,HERE/'factor') for p in sub.iterdir()
        if p.is_file() and not p.name.startswith('.')}
    for name in DOCS+['factor/'+k for k in FACTOR_DOCS]:
        for link in re.findall(r'\]\(([^)]+)\)',(HERE/(name+'.md')).read_text()):
            if link.startswith('https://'):continue
            assert ((HERE/name).parent/link).exists(),(name,link)
    print('Checked',len(evidence),'evidence',len(src_list),'sources',deps,'external dependencies')
    print('Bytes',sum((G/x).stat().st_size for x in evidence),sum((HERE/x).stat().st_size for x in src_list))
if __name__=='__main__':check()
