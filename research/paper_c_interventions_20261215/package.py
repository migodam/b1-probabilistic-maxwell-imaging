"""Assemble the study release without private inputs, journals or process logs."""
from rfcore import *
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
def build(target):
    root=V.parents[1]
    paths=[p for p in V.rglob('*') if p.is_file() and not any(a.startswith('.') or a=='__pycache__' for a in p.relative_to(V).parts)]
    for sub in ['legal','truth','pred','seeds']:paths.extend((D/sub).glob('*.npz'))
    paths.extend(D.glob('*locked*.json'))
    paths.extend(D/'em3d'/r['relative_path'] for r in read('../em3d/PACK_FILES.csv'))
    for key in KEYS:
        for sub in ['input','truth']:paths.append(O/'kits'/sub/(key+'_reciprocal.npz'))
    with ZipFile(target,'w',allowZip64=True) as z:
        for p in sorted(paths):
            z.write(p,p.relative_to(root),compress_type=ZIP_STORED if p.suffix in ('.npz','.pdf') else ZIP_DEFLATED)
    print(target.name,len(paths),target.stat().st_size)
if __name__=='__main__':build(D/'paper-c-20261215.zip')
