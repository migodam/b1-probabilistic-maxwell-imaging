"""Recreate the exact moments release manifest from the terminal receipts and whitelisted paths."""
from pathlib import Path
import json,csv,re
import numpy as np
HERE=Path(__file__).resolve().parent
U=HERE.parent
ROOT=HERE.parents[2]
J=ROOT/'.artifacts'/U.name
G=J/HERE.name
MODS='attribution confirm check_tangents double figures forecast freeze grade history manifest mechanism nominal online provenance readback register runtime solver tables verify'.split()
DOCS='CLAIM_ZH FREEZE_ZH HANDOFF_ZH REPORT_ZH TABLES_ZH THEORY_ZH'.split()
STATS='LOCK mechanism post_seal precision relinearized summary verification'.split()
ART='paired visibility comparisons means_new means_replay sections_replay sections_new'.split()
NROW=dict(components=216,deltas=72,generator=6,guidance=48,history=30,matched_steps=72,
          material_split=72,mechanism=48,observations=36,oracle=12,precision=48,relinearized=48,
          scores=48,signed=144,stages=48,visibility=72,visibility_blocks=7776,visibility_ridge=12)
LOG='attribution check_tangents double forecast grade history mechanism nominal online provenance verify'.split()
EVIDENCE=['materials.json','bare.json','seal.json','confirmation/legal.npz','confirmation/sealed.npz',
          'confirmation/acquisition.json']+[k+'.npz' for k in
          'materials bare nominal predictions double tangent block_gram'.split()]+[k+'.log' for k in LOG]
SOURCE=['manifest.txt','PACKAGE_FILES.csv','EXTERNAL_INPUTS.csv','trajectory.csv','quadratics.csv','replayed_steps.csv','moment_steps.csv','path_materials.csv']+[
    k+'.'+suffix for suffix,keys in [('py',MODS),('md',DOCS),('json',STATS),('csv',NROW),('png',ART),('pdf',ART)] for k in keys]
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
    inputs += [('shared',U/'cavity_refine'/(k+'.py')) for k in ('common','detail','reconstruct','formal','develop_inputs')]
    package=ROOT/".artifacts"/high/"closed_modal"
    inputs += [("physics_contract",package/"contract.json"),("legal_measurements",package/"legal.npz"),
               ("post_bare_design_then_post_seal_score",package/"sealed.npz")]
    inputs += [('optional_post_seal_history',J/'cavity_trajectory'/k) for k in ('seal.json','predictions.npz')]
    write('EXTERNAL_INPUTS.csv',inputs)
    return len(inputs)

def check():
    lock=json.loads((HERE/'LOCK.json').read_text())
    seal=json.loads((G/'seal.json').read_text())
    gen=json.loads((G/'confirmation'/'acquisition.json').read_text())
    assert seal['prediction_seal'] and seal['lock']==lock and gen['count']==6
    assert [r['seed'] for r in gen['rows']]==lock['seeds']
    assert (lock['created_utc_s']<gen['at_epoch_s']<seal['at_epoch_s']<seal['bare_at_epoch_s']
            <seal['forecast_at_epoch_s']<json.loads((HERE/'summary.json').read_text())['score_epoch_s'])
    assert [(r['object_id'],r['arm']) for r in seal['rows']]==[(o,a) for o,s in zip(seal['ids'],lock['schedule']) for a in s]
    assert len(seal['rows'])==48 and seal['arms']==['C0','N','D','B']
    assert all((r['charged_s']<=210 and r['selected_s']<=180 and r['kkt_detail']<=1e-5 and r['mean_error']<1.e-9)==r['eligible'] for r in seal['rows'])
    evidence=sorted(EVIDENCE+[f'{obj}_{a}.npz' for obj in seal['ids'] for a in seal['arms']])
    assert len(evidence)==len(set(evidence))==72
    assert len(SOURCE)==len(set(SOURCE))
    assert set(evidence)=={str(p.relative_to(G)) for d in (G,G/'confirmation') for p in d.iterdir()
                           if p.is_file() and not p.name.startswith('.')}
    for f in evidence:
        p=G/f
        assert p.is_file() and not p.is_symlink()
        if f.endswith('.npz'):
            with np.load(p,allow_pickle=False) as n:
                for key in n.files:
                    a=n[key]
                    assert a.dtype.kind in 'US' or np.isfinite(a).all()
                if f.startswith(('pmpc','p5mo')):
                    assert n['x'].size==216 and n['u'].size==1728
                    tr,qp,record,info=json.loads(str(n['trace_json']))
                    assert len(tr)==record['probes']==len(n['waves'])
                    if record['arm'] in ('B','N'):assert n['field_weights'].size==3745
                if f=='predictions.npz':
                    for k,d in [('u',(12,12,12)),('x',(6,6,6)),('h1',(2,4)),('h2',(8,4,4))]:
                        assert n[k].shape==(12,4,*d)
        if f.endswith('.log') or f.endswith('.json'):
            assert not re.search('token|credential|private.key|/Volumes/|/Users/|password',p.read_text(),re.I)
    with (HERE/'manifest.txt').open('w') as file:
        for name in evidence:file.write(name+'\n')
    for name in MODS:
        src=HERE/(name+'.py')
        compile(src.read_text(),src.name,'exec')
    for name,num in NROW.items():
        assert len(rows(name))==num,(name,num,len(rows(name)))
    totals=json.loads((HERE/'verification.json').read_text())['totals']
    assert len(rows('trajectory'))==totals['probes']
    assert len(rows('quadratics'))==totals['quadratics']
    rr=json.loads((HERE/'relinearized.json').read_text())
    assert rr['transitions']==totals['transitions']==len(rows('replayed_steps')) and rr['qps']==totals['detail_qps']==len(rows('moment_steps'))
    assert rr['max_qp']<1.e-5 and rr['max_secant']<1.e-7 and rr['max_error']<1.e-7
    assert len(rows('path_materials'))==48+sum(int(r['accepted_detail']) for r in seal['rows'])
    primary=[r for r in rows('visibility') if r['band']=='fit' and r['subset']=='active']
    ridge=rows('visibility_ridge')
    assert len(primary)==len(ridge)==12
    assert max(float(s['gram_rel']) for s in ridge)<1.e-8
    assert max(abs(float(s['ratio'])-float(r['main'])) for s,r in zip(ridge,primary))<1.e-9
    for path in HERE.glob('*.md'):
        assert path.name in SOURCE
    for path in HERE.glob('*.py'):
        assert path.name in SOURCE
    assert len(set(r['observation_id'] for r in rows('observations')))==36
    for name in STATS:json.loads((HERE/(name+'.json')).read_text())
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
