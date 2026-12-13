"""Build the standalone RF workspace. The independent array archive carries the large endpoints."""
from common import *
from zipfile import ZipFile, ZIP_DEFLATED
from shutil import copy2
def paths():
    paths=[V]
    for folder,files in [
        (R/'port_maxwell_hardware_bench_20261209','calibration.py touchstone_io.py bench.py circuit_twin.py simulate.py'),
        (R/'port_maxwell_regime3_dispersive_closure_20261209','branch_history.py branch_model.py branch_study.py'),
        (R/'port_maxwell_full_audit_remediation_20261211','b_regime3_run.py b_regime3_freeze.json'),
        (R/'pm_ext_p8_causal_loewner_debye_20261212','a_vf.py'),
        (A,'a_model.py challenge.json fresh.json'),
        (P/'evidence','edge.csv edge2.csv'),
        (ROOT/'.artifacts'/K.name/'freq','inputs vault'),
        (ROOT/'.artifacts'/A.name/'a','legal/r0064.npz legal/r0071.npz fresh/legal/r0008.npz'),
        (ROOT/'.artifacts'/P.name/'edge/raw','Table6c27.txt Notes_and_Licence.txt'),
        (O,'raw blind legacy fault sensitivity mems multi external kits chord em large scattering additive')]:
        paths.extend(folder/x for x in files.split())
    for path in paths:
        if not path.exists():raise FileNotFoundError(path)
        for f in sorted(path.rglob('*')) if path.is_dir() else [path]:
            if f.is_file() and not f.name.startswith('.') and f.suffix not in ('.pyc','.partial','.zip'):yield f
if __name__=='__main__':
    if len(sys.argv)>1:
        dest=Path(sys.argv[1])
        for p in paths():
            other=dest/p.relative_to(ROOT)
            other.parent.mkdir(exist_ok=True,parents=True)
            copy2(p,other)
    else:
        with ZipFile(O/'tmtt-rf-20261213.zip','w',ZIP_DEFLATED,compresslevel=4) as z:
            for p in paths():z.write(p,p.relative_to(ROOT))
