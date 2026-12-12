"""Bundle the study and saved predictions. Do not include the measured Fresnel input."""
from pathlib import Path
import zipfile
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=ROOT/'.artifacts'/HERE.name
SOURCE={
 'port_maxwell_highres_3d_benchmark_20261211':'physics.py mps_physics.py acquire.py contract.py stages.py reconstruct.py score.py material_polish.py FREEZE_ZH.md',
 'port_maxwell_parasitic_ceiling_break_20261209':'design.py network.py',
 'port_maxwell_gpu_fresnel_20261207/refine':'kernel3.py fresnel_dbim.py cie3d.py fresnel_geometry_score.py PACKETS_ZH.md TWOSPHERES_ZH.md CIE3D_CONTRACT.md',
 'port_maxwell_full_audit_remediation_20261211':'evidence/d_fresnel_summary.csv',
}
def sources():
    for folder,files in SOURCE.items():
        for file in files.split():yield ROOT/'research'/folder/file
    for f in sorted(HERE.rglob('*')):
        if f.is_file() and f.suffix in ('.py','.csv','.md','.json','.html','.npz','.png','.pdf','.c','.sh','.txt','.ipynb'):
            yield f
def evidence():
    for folder in ('legal','vault','ref32/legal','ref32/vault'):
        for p in sorted((DATA/'acquisition'/folder).iterdir()):
            if p.suffix in ('.npz','.json'):yield p
    for folder in ('runs','predictions','replay','cpu5','step4'):
        for p in sorted((DATA/'synthetic'/folder).iterdir()):
            if p.suffix in ('.npz','.json'):yield p
    for suffix in ('','_cpu5','_step4'):yield DATA/'synthetic'/('sealed'+suffix+'.json')
    for target in ('target-01','target-03'):
        for arm in ('DBIM','CIE-I','PS-CIE-I','CIE','PS-CIE','DR','Port-DR'):
            for fname in ('receipt.json','sealed.npz','readout.json','prediction.npz'):
                yield DATA/'fresnel'/target/arm/fname
if __name__=='__main__':
    dest=DATA/'pm-p2-spectral-20261212-replay.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for path in [*sources(),*evidence()]:z.write(path,path.relative_to(ROOT))
    print(dest,dest.stat().st_size)
