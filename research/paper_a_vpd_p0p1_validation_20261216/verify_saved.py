"""Recompute endpoint and cost tables from saved arrays only, with no GPU imports."""
from pathlib import Path
import tempfile,os,sys,shutil,subprocess,csv
import numpy as np
from cases import D,FOLD
def main():
    if not (FOLD/'fit').is_dir():
        raise SystemExit('Extract paper-a-vpd-p0p1.zip first. A source-only checkout has no prediction files.')
    with tempfile.TemporaryDirectory(dir=D,prefix='.score-') as td:
        root=Path(td)/'replay'
        root.mkdir()
        for file in D.glob('*.py'):shutil.copy2(file,root/file.name)
        shutil.copytree(D/'source',root/'source')
        (root/'tables').mkdir();(root/'data').mkdir()
        for name in ['offline','train','fit','replay']:
            (root/'data'/name).symlink_to(FOLD/name,target_is_directory=True)
        for command in ['score.py','diagnostics.py grid failures','accounting.py']:
            subprocess.run([sys.executable,*command.split()],cwd=root,check=True)
        n=0
        for g in ('Y','Y60','YI','E','E0','H'):
            name=g+'_results.csv'
            def rows(path):
                with path.open() as f:return list(csv.DictReader(f))
            a=rows(D/'tables'/name);b=rows(root/'tables'/name)
            assert len(a)==len(b)
            for r,s in zip(a,b):
                assert all(s[k]==r[k] for k in ('object','instrument','band','input','method','peak','selected','joint','waves','failed','stop'))
                cols=['fine_rel','fine_iou','H1','H2','H1_noisy','H2_noisy','train','train_check','fine_background','fine_inside','floor','ceiling','batch_wall_s']
                np.testing.assert_allclose([float(r[k]) for k in cols],[float(s[k]) for k in cols],rtol=1e-11,atol=1e-12)
            n+=len(b)
            f=g+'_images.npz'
            with np.load(FOLD/f) as p,np.load(root/'data'/f) as q:np.testing.assert_array_equal(p['x'],q['x'])
        assert n==1536
        print(n,'saved reconstructions and their scores reproduced.')
if __name__=='__main__':main()
