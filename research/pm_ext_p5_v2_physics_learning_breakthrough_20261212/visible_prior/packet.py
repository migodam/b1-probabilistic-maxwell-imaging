"""Build the allowed training packet. Run in the project root with one output path."""
import io
from pathlib import Path
import sys
import zipfile
import numpy as np

here = Path(__file__).resolve().parent
job = Path('.artifacts')/here.parent.name
H = 'port_maxwell_highres_3d_benchmark_20261211'
O = 'port_maxwell_gpu_fresnel_20261207'

def build(out):
    arrays = {}
    for name,count,start in [('train',200,250612000),('val',25,250622000)]:
        voxels, families = [], []
        for i in range(count):
            with np.load(job/'data'/name/f'{i:04d}.npz',allow_pickle=False) as f:
                assert int(f['seed'])==start+i
                x = np.array(f['x24'], np.float32).reshape((24,)*3)
                assert np.isfinite(x).all() and x.min()>=0 and x.max()<=5.5
                voxels.append(x)
                families.append(str(f['family'].item()))
        arrays[name] = np.stack(voxels)
        arrays[name+'_family'] = np.array(families)
    with np.load(Path('.artifacts')/H/'legal/design.npz',allow_pickle=False) as d:
        arrays['freq'] = d['frequency_ghz'][:4]
        assert np.allclose(arrays['freq'], [2.4,3.,3.6,4.2])
        arrays['gamma'] = d['gamma'][:4]
        assert arrays['gamma'].shape==(4,24,12)
    mem = io.BytesIO()
    np.savez(mem,**arrays)
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('objects.npz',mem.getvalue())
        z.write(job/'cell/model.npz','cell.npz')
        for name in ('model.py','train.py','FREEZE_ZH.md'):
            z.write(here/name,name)
        z.write(here.parent/'phase_prior/guide.py','cell_guide.py')
        z.write('research/port_maxwell_parasitic_ceiling_break_20261209/network.py','network.py')
        z.write(Path('research')/H/'physics.py','fixture/physics.py')
        z.write(Path('research')/O/'refine/kernel3.py',O+'/refine/kernel3.py')

if __name__=='__main__':
    build(sys.argv[1])
