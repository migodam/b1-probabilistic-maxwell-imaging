"""Inventory two source/evidence trees and the minimum shared data. No network access."""
from pathlib import Path
import csv,json,sys,re
ROOT=Path(__file__).resolve().parents[3]
r=Path(__file__).resolve().parent.relative_to(ROOT)
v=Path('.artifacts')/r.parent.name/r.name
u=r.parent
def files(tree):
    return sorted(p for p in tree.rglob('*') if p.is_file() and not p.name.startswith('.') and '__pycache__' not in p.parts)
def write(path,columns,rows):
    with path.open('w',newline='') as f:
        dst=csv.writer(f)
        dst.writerow(columns)
        dst.writerows(rows)

def run():
    if Path.cwd()!=ROOT:raise ValueError('Run at the project root')
    ext=[('shared',u/'implicit.py'),('shared',u/'cavity'/'engine.py'),('offline_history',u/'cavity'/'scores.csv')]
    for source,items in [
        ('port_maxwell_highq_parasitic_20261209','geometry.py score_window.py window.py'),
        ('port_maxwell_parasitic_ceiling_break_20261209','acquire.py design.py evaluate.py fit.py forward.py inverse.py network.py'),
        ('port_maxwell_vector_20261206','pilot_yee.py pilot_vec_cavity.py')]:
        ext.extend(('shared',Path('research')/source/p) for p in items.split())
    data=Path('.artifacts/port_maxwell_highq_parasitic_20261209/closed_modal')
    ext.extend([('physics_contract',data/'contract.json'),('legal_measurements',data/'legal.npz'),('post_seal_only',data/'sealed.npz')])
    assert all(path.is_file() for k,path in ext)
    write(r/'EXTERNAL_INPUTS.csv',['role','path'],ext)
    out=r/'PACKAGE_FILES.csv'
    paths=sorted(set(files(r)+files(v)+[out]))
    for p in paths:
        assert 'private' not in str(p) and p.suffix in ('.py','.json','.md','.pdf','.png','.csv','.npz','.log')
        if p.suffix=='.py':compile(p.read_text(),str(p),'exec')
        if p.suffix=='.json':json.loads(p.read_text())
        if p.suffix=='.md':
            for href in re.findall(r'\]\(([^)]+)\)',p.read_text()):
                if href.startswith(('https://','http://','#')):continue
                assert (p.parent/href).exists() or (p.parent/href)==out,(p,href)
    def kind(p):return 'source' if p.is_relative_to(r) else 'evidence'
    write(out,['role','path'],[(kind(p),p) for p in paths])
    for k in ['source','evidence']:
        group=[p for p in paths if kind(p)==k]
        print(k,len(group),sum(p.stat().st_size for p in group),'direct',sum('direct' in p.parts for p in group))
    print('dependencies',len(ext))
if __name__=='__main__':run()
