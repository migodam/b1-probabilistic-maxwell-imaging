import io,zipfile,base64,zlib
import numpy as np
from pathlib import Path
here=Path(__file__).resolve().parents[1]
a=Path('.artifacts')/'pm_ext_p2_fixedpoint_spectral_20261212'
d=Path('research')/a.name
pack=io.BytesIO()
with zipfile.ZipFile(pack,'w',zipfile.ZIP_DEFLATED) as z:
    for folder,files in [(a.name,['cloud_replay.py','spectrum3d.py']),
        ('port_maxwell_highres_3d_benchmark_20261211',['physics.py','contract.py']),
        ('port_maxwell_gpu_fresnel_20261207/refine',['kernel3.py']),
        ('port_maxwell_parasitic_ceiling_break_20261209',['network.py','design.py'])]:
        for f in files:z.write(Path('research')/folder/f)
    for shape in ['eccentric_core_shell_high','hollow_cube_high']:
        p=Path('.artifacts')/a.name/'acquisition/vault'/(shape+'.npz')
        x=io.BytesIO()
        with np.load(p) as q:np.savez(x,x_projected=q['x_projected'])
        z.writestr(str(p),x.getvalue())
    z.write(Path('research')/here.name/'wave'/'anderson.py')
script="""import base64,subprocess,zipfile,io,sys,tempfile
with tempfile.TemporaryDirectory(prefix='p2ac_',dir='/content') as staging:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(%r))) as z:z.extractall(staging)
    subprocess.run([sys.executable,'-B','-u',%r,'/content/p2v2l4_aa24.csv','24','420'],cwd=staging,check=True)
"""%(base64.b64encode(pack.getvalue()).decode(),str(Path('research')/here.name/'wave'/'anderson.py'))
(Path('.artifacts')/here.name/'aa24.py').write_text(script)
