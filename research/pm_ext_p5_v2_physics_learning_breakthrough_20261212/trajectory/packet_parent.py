"""Reference comparator uses no trained weights and sees only the raw admissible records."""
from pathlib import Path
import sys,io,zipfile,numpy as np
LOC=Path(__file__).resolve().parent.parent/'denoise'/'parent_gpu'
U=LOC.parents[1]
ROOT=U.parents[1]
H=U.parent/'port_maxwell_highres_3d_benchmark_20261211'
P=U.parent/'pm_ext_p5_physics_learning_20261212'
L=U.parent/'port_maxwell_parasitic_ceiling_break_20261209'
F=U.parent/'port_maxwell_gpu_fresnel_20261207'
SRC=ROOT/'.artifacts'/H.name/'legal'
OUT=ROOT/'.artifacts'/U.name/'trajectory/parent_gpu'
sys.path.insert(0,str(H))
from contract import TARGETS
def make(file):
    files=[LOC/'execute.py',U/'gpu.py',U/'krylov.py',U/'ports.py',P/'rf.py',L/'design.py',L/'network.py',
        F/'refine/kernel3.py']+[H/k for k in ('contract.py','physics.py','reconstruct.py','extend.py','material_polish.py')]
    with zipfile.ZipFile(file,'w',zipfile.ZIP_DEFLATED) as pack:
        for f in files:pack.write(f,f.relative_to(ROOT).as_posix())
        for target in TARGETS:
            for sn in ('70','80'):
                root='inputs/'+target+'_'+sn+'/legal/'
                for src,fields in [(target,('coded_'+sn,'coded_sigma_'+sn)),('design',('n','gamma'))]:
                    with np.load(SRC/(src+'.npz')) as data:
                        buf=io.BytesIO()
                        np.savez_compressed(buf,**{k:data[k] for k in fields})
                        pack.writestr(root+src+'.npz',buf.getvalue())
def receive(file):
    keys={f'{n}_{sn}' for n in TARGETS for sn in (70,80)}
    with zipfile.ZipFile(file) as f:
        for n in f.namelist():
            name=Path(n);target=OUT/name
            assert not name.is_absolute() and not set(name.parts)&{'..','legal'} and name.parts[0] in keys
            assert len(name.parts)<=3 and name.suffix in ('.json','.npz') and target.resolve().is_relative_to(OUT.resolve())
            target.parent.mkdir(exist_ok=True,parents=True)
            if target.exists():continue
            part=target.with_suffix('.part')
            part.write_bytes(f.read(n));part.replace(target)
    print('downloaded parent records',len(list(OUT.glob('*/dispatch.json'))))
if __name__=='__main__':
    action,filename=sys.argv[1:]
    assert action in ('make','receive')
    (make if action=='make' else receive)(Path(filename))
