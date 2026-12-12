"""Prepare a separate scoring directory after the prediction manifest has returned."""
from pathlib import Path
import numpy as np,sys,io
import zipfile
P=Path(__file__).resolve().parent
S=P.parent.name
A=Path('.artifacts')
O=A/S
assert (O/'cavity'/sys.argv[1]/'seal.json').is_file()
ref=A/'port_maxwell_sensitivity_and_nullspace_20261210'/'jacobian_nullspace'
case='port_maxwell_highq_parasitic_20261209'
with zipfile.ZipFile(O/'private'/'offline.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for file in ('score.py','residual.py'):
        z.write(P/file,Path('research')/S/'cavity'/file)
    for file in ('port_maxwell_sensitivity_and_nullspace_20261210/jacobian_nullspace.py',
                 case+'/score_window.py'):
        z.write(Path('research')/file)
    for g in ('closed_modal','near'):
        z.write(A/case/g/'sealed.npz')
        for p in ref.glob(g+'__*__switch.npz'):
            with np.load(p) as f:
                buf=io.BytesIO()
                np.savez(buf,**{k:f[k] for k in ('dimension_cutoffs','raw_material_truth','right_singular_vectors','J_real')})
                z.writestr(str(p),buf.getvalue())
