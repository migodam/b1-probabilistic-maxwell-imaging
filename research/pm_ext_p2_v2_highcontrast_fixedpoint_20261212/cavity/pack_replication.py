"""Colab source and exactly the old 18 legal training files plus the public codebook."""
from pathlib import Path
import base64,io,zipfile
D=Path(__file__).resolve().parent
name=D.parent.name
root=D.parents[2]
path=root/'.artifacts'/name
buf=io.BytesIO()
legal=sorted((path/'cavity/transfer/Cover/24/legal').glob('random*.npz'))
assert len(legal)==18
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
    for p in [*D.glob('*.py'),D/'codebook.npz',*legal]:z.write(p,p.relative_to(root))
script="""import zipfile,io,base64,subprocess,sys,os
from pathlib import Path
def launch_pec_rep():
    root=Path('/content/p2v2rep')
    root.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(%r))) as z:z.extractall(root)
    with (root/'rep.log').open('a') as f:
        proc=subprocess.Popen([sys.executable,'-B','-u',%r],cwd=root,stdin=subprocess.DEVNULL,
             stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    print('PEC TV process',proc.pid)
launch_pec_rep()
"""%(base64.b64encode(buf.getvalue()).decode(),str((D/'replication_replay.py').relative_to(root)))
(path/'pec_replication.py').write_text(script)
