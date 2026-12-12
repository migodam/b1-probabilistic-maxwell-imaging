"""Release source, synthetic evidence and derived Fresnel files. No remote session data."""
from pathlib import Path
import json,zipfile
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=ROOT/'.artifacts'/HERE.name
P2='pm_ext_p2_fixedpoint_spectral_20261212'
SOURCES={
    'port_maxwell_highres_3d_benchmark_20261211':'physics.py mps_physics.py acquire.py contract.py stages.py reconstruct.py score.py material_polish.py FREEZE_ZH.md',
    'port_maxwell_parasitic_ceiling_break_20261209':'design.py network.py',
    'port_maxwell_gpu_fresnel_20261207':'bench_dyadic.py',
    'port_maxwell_gpu_fresnel_20261207/refine':'kernel3.py fresnel_dbim.py cie3d.py batched_vie.py gpu_backend.py fourier_local.py block_recycle.py fresnel_geometry_score.py PACKETS_ZH.md TWOSPHERES_ZH.md CIE3D_CONTRACT.md',
    'port_maxwell_full_audit_remediation_20261211':'evidence/d_fresnel_summary.csv',
    P2:'spectrum3d.py cloud_replay.py results/spectrum3d.csv',
    P2+'/acquisition':'fine.py block.py audit.py README.md'
}
def sources():
    for folder,files in SOURCES.items():
        for file in files.split():yield ROOT/'research'/folder/file
    for f in sorted(HERE.rglob('*')):
        if not f.is_file() or f.name.startswith('.'):continue
        p=f.relative_to(HERE)
        if p.parts[0]=='fresnel2':
            q=p.parts[2:] if p.parts[1]=='edge' else p.parts[1:]
            ok=((len(q)==1 and f.suffix in ('.py','.md','.html')) or
                (len(q)==2 and q[0]=='evidence' and (f.suffix in ('.csv','.json','.md','.html') or
                     q[1] in ('materials.npz','eigenvalues.npz'))) or
                (len(q)==2 and q[0]=='figures' and f.suffix in ('.png','.pdf')))
            if not ok:continue
        if p.parts[0]=='fresnel':
            ok=((len(p.parts)==2 and f.suffix in ('.md','.py','.html')) or
                (len(p.parts)==3 and p.parts[1]=='evidence' and
                    (f.suffix in ('.csv','.json','.md','.html') or f.name in ('materials.npz','eigenvalues.npz'))) or
                (len(p.parts)==3 and p.parts[1]=='figures' and f.suffix in ('.png','.pdf')))
            if not ok:continue
        if f.suffix in ('.py','.csv','.md','.json','.html','.npz','.png','.pdf','.sh','.txt','.in','.ipynb','.toml','.sha256'):
            yield f
def evidence():
    for name in ['eccentric_core_shell_high','hollow_cube_high']:
        yield ROOT/'.artifacts'/P2/'acquisition/vault'/(name+'.npz')
    for sub in ['legal','vault','ref32/legal','ref32/vault','checkpoints','ref32/checkpoints','logs']:
        for p in sorted((DATA/'acquisition'/sub).iterdir()):
            if p.is_file() and p.suffix in ('.json','.npz','.log'):yield p
    for sub in ['24','32','32_cut','tiny','early','formal','order','coded','cover','refined','transfer','depth','large','pole','replication']:
        assert (DATA/'cavity'/sub).is_dir()
        for p in sorted((DATA/'cavity'/sub).rglob('*')):
            if p.is_file() and p.suffix in ('.json','.npz','.csv'):yield p
    for name in ('generated.csv','sealed.json'):yield DATA/'cavity'/name
    spec=json.loads((HERE/'synthetic/release_whitelist.json').read_text())
    assert ROOT/spec['base']==DATA/'synthetic'
    for path in spec['include']:
        assert '..' not in Path(path).parts and not Path(path).is_absolute()
        f=DATA/'synthetic'/path
        if path.endswith('/'):
            assert f.is_dir(),f
            for p in sorted(f.rglob('*')):
                if p.is_file() and p.suffix in ('.json','.npz','.csv'):yield p
        elif f.is_file():yield f
        else:assert path.endswith('.log'),path
    spec=json.loads((HERE/'synthetic2/release_whitelist.json').read_text())
    assert ROOT/spec['base']==DATA/'synthetic2'
    for path in spec['include']:
        assert '..' not in Path(path).parts and not Path(path).is_absolute()
        f=DATA/'synthetic2'/path
        if path.endswith('/'):
            assert f.is_dir(),f
            for p in sorted(f.rglob('*')):
                if p.is_file() and p.suffix in ('.json','.npz','.csv'):yield p
        else:
            assert f.is_file(),f
            yield f
    for key in ('fixed','fresh','challenge','dev1','dev2','dev3','blind','known','post','swaps','confirm','allfreq','tail','cross','stagger'):
        src=DATA/'resonance'/key
        assert src.is_dir(),src
        for p in sorted(src.rglob('*')):
            if p.is_file() and p.suffix in ('.npz','.json','.csv'):yield p
    yield from sorted((DATA/'resonance').glob('*_check.csv'))
def build():
    target=DATA/'pm-p2-v2-resonant-20261212-replay.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in [*sources(),*evidence()]:
            assert not p.is_symlink() and p.is_file(),p
            assert not p.is_relative_to(DATA/'fresnel') and not p.is_relative_to(DATA/'fresnel2')
            mode=zipfile.ZIP_STORED if p.suffix in (".gz",".npz",".png",".pdf") else zipfile.ZIP_DEFLATED
            z.write(p,p.relative_to(ROOT),compress_type=mode)
    print(target,target.stat().st_size)
if __name__=='__main__':build()
