"""Diagnostics only receive a single estimated material and its nominal noise scale."""
from packet import *
def make_probe(dest,group):
    schedule=json.loads((Z/'evidence/lock.json').read_text())
    assert group in ('old','seam')
    tag='u'+str(schedule['step'])
    files=[U/k for k in ['inversion.py','lm.py','lift.py','krylov.py','gpu.py','sensitivity.py','ports.py','prior.py',
        'phase_prior/guide.py','phase_prior/__init__.py','refinement/prefix.py','refinement/solver.py','native/physical.py',
        'denoise/anchor.py','localfield/active.py','localfield/fixture_bank.py','localfield/fast.py','localfield/probe_wave.py']]
    files += [H/'contract.py',H/'physics.py',P/'rf.py',F/'refine/kernel3.py',L/'design.py',L/'network.py']
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(f,f.relative_to(ROOT))
        add(z,S/'legal/design.npz',['frequency_ghz','hold_frequency_ghz','gamma','background_s','n','n_truth'])
        paths=sorted((K/'results'/group).glob('*_A.npz'))
        assert len(paths)==12
        for path in paths:
            meta=json.loads(path.with_suffix('.json').read_text())
            assert meta['arm']=='A' and meta['group']==group and meta['t']==schedule['step']
            buf=io.BytesIO()
            with np.load(path) as v:np.savez_compressed(buf,material=v[tag+'_material'],sigma=meta['sigma'])
            z.writestr((K/'diagnostic_input'/path.name).relative_to(ROOT).as_posix(),buf.getvalue())
def get_probe(dest,group):
    out=K/'audits'
    out.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(dest) as z:
        for name in z.namelist():
            assert re.fullmatch(group+r'0[0-5]_(70|80)_A\.(npz|json)',name)
            p=out/name
            if not p.exists():
                t=p.with_suffix('.part')
                t.write_bytes(z.read(name));t.replace(p)
if __name__=='__main__':
    op,g,p=sys.argv[1:]
    assert g in ['old','seam'] and op in ['make','receive']
    (make_probe if op=='make' else get_probe)(p,g)
