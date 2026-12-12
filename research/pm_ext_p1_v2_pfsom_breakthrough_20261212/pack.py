"""Bundle analysis files, forecasts and legal synthetic inputs only. No Colab state."""
from pathlib import Path
import zipfile
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
CACHE=ROOT/'.artifacts'/D.name
NAME=CACHE/'pm-ext-p1-v2-pfsom-breakthrough-20261212-replay.zip'

def pack():
    files={p for p in D.rglob('*') if p.is_file() and p.suffix in (
        '.py','.md','.html','.csv','.json','.svg','.png','.pdf','.npz','.sh','.css')}
    for part,globs in {
        'cavity':('L*/fits/*.npz','L*/seal.json','witness/*.npz'),
        'highres':('legal.zip','legal_original.zip','budget_v0/*.npz','clock_jobs.npz','clock_answers.npz','partial42.zip','interrupted_session_1.log','p1v2d_interrupted/recovery.log','p1v2e_interrupted/grouped.log',
                   'p1v2e_interrupted/predictions/hollow_e06_70_*.npz',
                   'p1v2d_interrupted/predictions/eccentric_core_shell_80_*.npz',
                   'p1v2d_interrupted/predictions/two_cubes_80_*.npz','legal/*.npz','legal/manifest.json','sealed_predictions.json',
                   'predictions/*.npz','extend/*.npz','extend_seal.json','cpu_timing/*.npz','cpu_timing/*.log','receipts/*.json'),
        'fresnel/public':('main/**/*.npz','main/**/*.json','angles/**/*.npz','angles/**/*.json')
    }.items():
        for pat in globs: files.update(p for p in (CACHE/part).glob(pat) if p.is_file())
    with zipfile.ZipFile(NAME,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in sorted(files):
            rel=f.relative_to(ROOT)
            assert 'private' not in rel.parts and not f.is_symlink()
            method=zipfile.ZIP_STORED if f.suffix in ('.zip','.npz','.pdf') else zipfile.ZIP_DEFLATED
            arc=str(rel).replace('/fresnel/public/','/fresnel/')
            z.write(f,arc,compress_type=method)
    print(NAME.name,len(files),NAME.stat().st_size)
if __name__=='__main__':pack()

