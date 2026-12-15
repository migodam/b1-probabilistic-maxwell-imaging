"""Whitelisted sources, measured inputs, and fitted arrays, excluding private working files."""
from pathlib import Path
from zipfile import ZipFile,ZIP_STORED
Z=Path(__file__).resolve().parent
P=Z.parent
repo=Z.parents[2]
A=repo/'.artifacts'/P.name
D=A/Z.name
def main():
    target=D/'paper-a-vpd-evidence.zip'
    directory=[P]+[A/k for k in ['primary','obs_primary','phase','obs_phase','repeat','fine20']]
    directory+=[D/k for k in ['balls','std','switched','yee','obs_bands','truth_bands','smallshift','challenge','lower']]
    directory+=[D/(stage+'_'+part) for stage in ('fit','grade') for part in ['primary','currents','bands','phase']]
    assert all(p.is_dir() for p in directory)
    with ZipFile(target,'x',compression=ZIP_STORED,allowZip64=True) as archive:
        for root in directory:
            allowed={'.npz','.csv','.json'}
            if root==P:allowed.update(['.py','.md','.sh','.svg','.pdf','.in','.html','.txt'])
            for file in sorted(root.rglob('*')):
                if file.is_symlink() or not file.is_file() or file.suffix not in allowed:continue
                if any(t.startswith('.') or t in ('private','__pycache__') for t in file.relative_to(root).parts):continue
                archive.write(file,file.relative_to(repo))
        print(len(archive.filelist),'files')
    print(target,target.stat().st_size)
if __name__=='__main__':main()
