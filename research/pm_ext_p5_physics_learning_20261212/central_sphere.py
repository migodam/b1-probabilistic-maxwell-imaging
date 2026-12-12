"""Post-score descriptive readout of the central sphere. No model selection."""
from common import *
import csv
if __name__=='__main__':
    p=HERE/'fresnel'
    assert (p/'summary.csv').exists()
    q=(np.arange(24)+.5)*160/24-80
    xyz=np.stack(np.meshgrid(q,q,q,indexing='ij'),axis=-1)
    mask=np.linalg.norm(xyz-[0.,0.,15.9],axis=-1)<=7.95
    rows=[]
    with np.load(p/'maps.npz') as arr:
        for arm in ('gt','DBIM','B'):
            x=arr['CubeSpheres_'+arm]
            rows.append(dict(reference_or_method=arm,centers=int(mask.sum()),
                             center_mean=float(x[mask].mean()),center_max=float(x[mask].max()),
                             center_above_threshold=int((x[mask]>=.50).sum()),
                             box_above_nominal_1_6=int((x>1.600001).sum()),box_max=float(x.max())))
    with (EVIDENCE/'central_sphere.csv').open('w') as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
