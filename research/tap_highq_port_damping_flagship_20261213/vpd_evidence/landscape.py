"""Convert sealed A1 trajectories to a self-contained, offline, interactive figure."""
from pathlib import Path
import numpy as np,json,sys
Z=Path(__file__).resolve().parent
A=Z.parents[2]/'.artifacts'/Z.parent.name/Z.name/'balls'
def create():
    atlas={}
    for tag in ['single','narrow','escape']:
        with np.load(A/(tag+'.npz')) as r:
            atlas[tag]=dict(names=r['names'].tolist(),maps=np.round(np.log10(np.maximum(r['surface'],1e-14)),4).tolist(),
                path=np.rint(r['trajectory'].reshape(len(r['names']),25,289,2)*1000).astype(int).tolist(),
                **{k:np.round(r[k].reshape(-1,289).astype(float),6).tolist() for k in ['cosine','chi_rel','raw_rel','passed']})
    html=(Z/'landscape.in').read_text()
    (Z/'landscape.html').write_text(html.replace('/*ATLAS*/null',json.dumps(atlas,separators=(',',':'))))
if __name__=='__main__':create()
