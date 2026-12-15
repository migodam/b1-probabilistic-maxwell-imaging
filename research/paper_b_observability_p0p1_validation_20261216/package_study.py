"""Distribution includes the exact source tree, observations, predicted end points and proof variables."""
from study import *
from zipfile import ZipFile,ZIP_STORED,ZIP_DEFLATED
def bundle():
    root=HOME.parents[1];folder=WORK/'release'
    folder.mkdir(exist_ok=True)
    assert WORK==root/'.artifacts'/HOME.name
    with ZipFile(folder/'paper-b-study.zip','w',allowZip64=True) as z:
        files=[f for f in HOME.rglob('*') if f.is_file() and '__pycache__' not in f.parts and not f.name.startswith('.')]
        for sub in ('truth','nominal','legal','waves','pred','extended','held','spectra','em/mesh','em/meshPilot'):
            files.extend(p for p in (WORK/sub).rglob('*') if p.suffix in ('.json','.npz'))
        files.extend((WORK/'em').glob('S?_*.npz'))
        files.extend(WORK/p for p in ['locked_predictions.json','logs/draws.txt','logs/freeze.log','logs/score.json','logs/directions.json','logs/diagnostics.json','logs/fit.log','logs/fit_tail.log','logs/last_three.log','logs/last_three.py','logs/acquire.log','logs/nominal.log','logs/analysis.log','logs/eval.log'])
        for p in sorted(files):
            z.write(p,p.relative_to(root),compress_type=ZIP_STORED if p.suffix in ['.npz','.pdf'] else ZIP_DEFLATED)
    print(len(files),'files in paper-b-study.zip')
def fields():
    root=HOME.parents[1];folder=WORK/'release'
    folder.mkdir(exist_ok=True)
    with ZipFile(folder/'paper-b-edge-fields.zip','w',allowZip64=True) as z:
        paths=sorted((WORK/'em/fields').glob('*.npz'));assert len(paths)==144
        for p in paths:z.write(p,p.relative_to(root),compress_type=ZIP_STORED)
    print(len(paths),'files in paper-b-edge-fields.zip')
if __name__=='__main__':
    if 'fields' in sys.argv:fields()
    else:bundle()
