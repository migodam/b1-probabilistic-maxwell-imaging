"""Raw-wave grid, feedback omission, combined error, and Hermitian real-angle audit."""
import json
from pathlib import Path
import numpy as np
from blind_models import make_array,select_array,apply_load
from compare_dev import compare

HERE=Path(__file__).resolve().parent

def add_angles(data):
    for row in data['rows']:
        c=row['whitened_cosine']
        row['angle_deg']=None if c is None else float(np.degrees(np.arccos(np.clip(c,-1,1))))
    return data

def collect():
    output=dict(definition="grid = candidate_full - reference_full; omission = candidate_zero_feedback - candidate_full; combined = grid + omission. Real angle uses Re(u^H v). One RMS per independent upper complex channel group per load.",blocks={})
    for b in ['T100','H1']:
        suffix='' if b=='T100' else '_H1'
        paths={k:HERE/('dev0_gap025_'+k+suffix+'.npz') for k in ('p23','p24','p25')}
        paths['spec26']=HERE.parent/'dev_quadrants'/f'spectral_n26_gap0.025_{b}.npz'
        paths['spec36']=HERE.parent/'dev_quadrants_high'/f'spectral_surface_n36_gap0.025_{b}.npz'
        paths['spec44']=HERE.parent/'dev_quadrants_44'/f'spectral_surface_n44_gap0.025_{b}.npz'
        a=select_array(make_array(.025),b)
        z=np.load(paths['p23'])['z'];zero=np.zeros_like(z)
        f=apply_load(z,zero,a,b,'full')[0]
        cur=dict(zero_material_raw_feedback_max_abs=float(np.max(np.abs(apply_load(z,zero,a,b,'drop_feedback')[0]-f))),
                 zero_material_raw_cross_deletion_max_abs=float(np.max(np.abs(apply_load(z,zero,a,b,'drop_cross')[0]-f))),comparisons={})
        for left,right in [('spec26','spec36'),('p23','p24'),('p23','spec36'),('p24','spec36'),('p23','spec26'),('p24','spec26'),('p24','p25'),('spec36','spec44'),('p25','spec44'),('p25','spec36'),('p24','spec44')]:
            if paths[left].exists() and paths[right].exists():
                data=add_angles(compare(paths[left],paths[right],.025,b))
                data['candidate']=paths[left].name; data['reference']=paths[right].name
                cur['comparisons'][left+'_vs_'+right]=data
        output['blocks'][b]=cur
    return output
if __name__=='__main__':
    receipt=collect()
    (HERE/'independent_dev0_audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
