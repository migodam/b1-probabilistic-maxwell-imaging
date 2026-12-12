"""Build the release asset from explicit study paths. Never include runtime state."""
from pathlib import Path
import re,zipfile
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
BASE=ROOT/'.artifacts'/D.name
NAME=BASE/'pm-ext-p1-pfsom-20261212-replay.zip'

def package():
    files=set()
    for source in D.rglob('*'):
        if (source.is_file() and source.name!='TASK_RESUME.md' and
            source.suffix in {'.md','.py','.sh','.c','.html','.json','.csv','.pdf','.svg','.png','.npz'}):
            files.add(source)
    for group,patterns in {
        'highres':('fit/*.npz','predictions/*.npz','failures/*.jsonl','sealed_predictions.json',
                   'first_round_files.txt','*.log'),
        'cavity':('fits/*.npz','scored/*.npz','equal_steps/*.npz','spectra/*.npz','seal.json','*.log'),
        'fresnel':('split/target-*.npz','main/target-*/*/*.json','angles/target-*/*/*.json',
                   'main/target-*/*/*.npz','angles/target-*/*/*.npz','t4/target-*.npz','log01','log03','*.log')
    }.items():
        folder=BASE/group
        for pattern in patterns:
            for source in folder.glob(pattern):
                if source.is_file() and not re.fullmatch(r'p(24|48)_\d+.npz',source.name):
                    files.add(source)
    for folder,pattern,count in (('highres','fit/*.npz',84),('highres','predictions/*.npz',84),
              ('cavity','fits/*.npz',84),('cavity','scored/*.npz',96),('cavity','equal_steps/*.npz',48),
              ('fresnel','main/target-*/*/prediction48.npz',6),('fresnel','main/target-*/*/prediction24.npz',6),
              ('fresnel','angles/target-*/*/prediction24.npz',6),('fresnel','t4/target-*.npz',18)):
        paths=set((BASE/folder).glob(pattern))
        assert paths<=files and len(paths)==count,(folder,pattern,len(paths))
    files.update((BASE/name) for name in ('geometry.log','defect.log') if (BASE/name).is_file())
    with zipfile.ZipFile(NAME,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for source in sorted(files):
            rel=source.relative_to(ROOT)
            assert not source.is_symlink() and 'private' not in rel.parts
            fmt=zipfile.ZIP_STORED if source.suffix in ('.pdf','.png','.npz') else zipfile.ZIP_DEFLATED
            z.write(source,rel,compress_type=fmt)
    print(NAME,len(files),'files',NAME.stat().st_size,'bytes')

if __name__=='__main__':package()
