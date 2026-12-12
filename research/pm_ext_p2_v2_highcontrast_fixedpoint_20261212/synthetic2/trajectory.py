"""Offline material-space traces reconstructed from saved physical parameters and sealed choice."""
from evaluate import ART, HERE, sha, conservative, overlap_data, overlap_metrics, save_csv
from geometry import lattice, metadata, render
from grid import tensor,arr,t
import json,numpy as np

def replay():
    root=ART/'formal'
    manifest=json.loads((root/'sealed.json').read_text())
    assert manifest['complete']
    for p,h in manifest['files'].items():assert sha(root/p)==h,p
    mapping=json.loads((ART/'formal_mapping.json').read_text())['inputs']
    n=22
    lat=lattice(n)
    entries=[]
    selected_errors=[]
    for ident in manifest['cases']:
        target=mapping[ident]['target']
        with np.load(ART.parent/'acquisition'/'vault'/(target+'.npz')) as v:y=v['x_fine']
        native=overlap_data(conservative(y,n),y)
        common=overlap_data(conservative(y,12),y)
        for m in manifest['methods']:
            f=ident+'_'+m
            meta=json.loads((root/'runs'/(f+'.json')).read_text())
            with np.load(root/'runs'/(f+'.npz')) as pool:params=pool['params']
            rows=[r for r in meta['history'] if r['n']==n and r['nf']==4]
            states={}
            for family in sorted({r['family'] for r in rows}):
                ids=[r['i'] for r in rows if r['family']==family]
                length=len(metadata(family)[0])
                for offset in range(0,len(ids),6):
                    subset=ids[offset:offset+6]
                    p=tensor(params[subset,:length],t.float32)
                    x=arr(render(family,p,lat,n)).reshape((-1,n,n,n))
                    states.update(zip(subset,x))
            for budget in ['full','wall180']:
                fpath=root/'predictions'/budget/(f+'.npz')
                if fpath.exists():
                    with np.load(fpath) as pred:
                        xref=pred['x']
                        approx=states[int(pred['selected'])]
                        err=np.linalg.norm(approx-xref)/np.linalg.norm(xref)
                        selected_errors.append(dict(ident=ident,target=target,method=m,budget=budget,material_relative=err))
                        assert err<1e-5,err
            for row in rows:
                x=states[row['i']]
                a=overlap_metrics(x,native)
                b=overlap_metrics(conservative(x,12),common)
                entries.append(dict(target=target,ident=ident,method=m,i=row['i'],seconds=row['seconds'],
                    family=row['family'],branch=row['branch'],stage=row['stage'],step=row['step'],train=row['train'],
                    rel_l2=b['rel_l2'],iou_30=b['iou_30'],native_rel_l2=a['rel_l2'],
                    native_fine_rel_l2=a['fine_rel_l2'],native_iou_30=a['iou_30']))
    save_csv(HERE/'formal'/'material_trace.csv',entries)
    save_csv(HERE/'formal'/'material_replay.csv',selected_errors)
    print('trajectory',len(entries),'max replay',max(r['material_relative'] for r in selected_errors))
if __name__=='__main__':replay()
