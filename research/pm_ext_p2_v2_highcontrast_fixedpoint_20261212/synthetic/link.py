"""Make a training-only bundle. Exclude scoring code and every vault path."""
import sys, tarfile
from pathlib import Path
here=Path(__file__).resolve().parent
research=here.parents[1]
root=research.parent
art=root/'.artifacts'/here.parent.name
pkg=art/'synthetic'/'training_only.tar.gz'
pkg.parent.mkdir(exist_ok=True,parents=True)
cases=[f'{a}_e{i:02d}' for a in ['shell','hollow','gap'] for i in (6,9,12)]
chosen=sys.argv[1:] or cases
assert set(chosen)<=set(cases)
with tarfile.open(pkg,'w:gz') as tar:
    def insert(p):tar.add(p,arcname=p.relative_to(root))
    for group,files in {
        'port_maxwell_gpu_fresnel_20261207/refine':'kernel3.py cie3d.py',
        'port_maxwell_highres_3d_benchmark_20261211':'physics.py contract.py stages.py',
        'port_maxwell_parasitic_ceiling_break_20261209':'design.py network.py'
    }.items():
        for file in files.split():insert(research/group/file)
    for file in ('vie.py','search.py','shapes.py','formal.py','block.py','projected.py','split.py',
             'forecast.py','cross.py','mechanism.py','held_audit.py','FORMAL_FREEZE_ZH.md','verify_lift.py'):
        if file=='FORMAL_FREEZE_ZH.md':
            tar.add(here/'FORMAL_SNAPSHOT_ZH.md',arcname=(here/file).relative_to(root))
        else:insert(here/file)
    for name in ['design',*chosen]:
        insert(art/'acquisition'/'legal'/(name+'.npz'))
print(pkg)
