from field import ROOT
from zipfile import ZipFile,ZIP_DEFLATED
def archive(label):
    with ZipFile(ROOT/(label+'.zip'),'w',ZIP_DEFLATED,compresslevel=1) as z:
        for f in sorted((ROOT/label).rglob('*')):
            if f.is_file() and f.suffix in ('.npz','.csv','.json'):z.write(f,f.relative_to(ROOT))
    print('bundled',label,flush=True)

