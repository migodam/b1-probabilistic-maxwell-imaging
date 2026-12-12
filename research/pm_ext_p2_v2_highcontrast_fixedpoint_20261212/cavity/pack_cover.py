"""Build a Colab entry script containing *only* public PEC source and the nominal network settings."""
from pathlib import Path
import base64,io,zipfile
D=Path(__file__).resolve().parent
name=D.parent.name
root=D.parents[2]
path=root/'.artifacts'/name
path.mkdir(parents=True,exist_ok=True)
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
    for p in D.glob('*.py'):z.write(p,p.relative_to(root))
    z.write(D/'codebook.npz',(D/'codebook.npz').relative_to(root))
script="""import zipfile,io,base64,subprocess,sys,os
from pathlib import Path
def launch_pec():
    root=Path('/content/p2v2pec')
    root.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(%r))) as z:z.extractall(root)
    with (root/'pec_cover.log').open('a') as f:
        proc=subprocess.Popen([sys.executable,'-B','-u',%r],cwd=root,stdin=subprocess.DEVNULL,
             stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    print('P2v2 PEC process',proc.pid)
launch_pec()
"""%(base64.b64encode(buf.getvalue()).decode(),str((D/'cover_replay.py').relative_to(root)))
(path/'pec_cover.py').write_text(script)


