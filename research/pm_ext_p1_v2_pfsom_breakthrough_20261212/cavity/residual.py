"""Offline only. Project physical residuals on the archived left singular directions."""
from common import *
import csv,sys
def analyse(loop):
    run=CACHE/loop
    assert (run/'seal.json').exists()
    tab=HERE/'evidence'/loop
    rows=[]
    for g in GEOS:
        with np.load(PARENT/g/'legal.npz') as z:
            y=z[COND+'_raw']
        for j in range(6):
            with np.load(ANCHOR/f'{g}__pmpc09_3d_{j+1:02}__truth__switch.npz') as z:
                k,r,n=z['dimension_cutoffs']
                U,_,_=np.linalg.svd(z['J_real'],full_matrices=False)
                t=z['raw_material_truth'].ravel()
            for file in sorted((run/'fits').glob(f'{g}__{j:02}__*.npz')):
                with np.load(file) as z:
                    meta=json.loads(z['receipt'].item())
                    a=upper(z['prediction']-y[j]).ravel()/meta['combined_component_sigma']
                    e=np.r_[a.real,a.imag]
                    v=U[:,:r].T@e
                    assert abs(e@e-meta['data_sse'])<1e-6
                    parts=[(v[:k]@v[:k]),(v[k:]@v[k:]),(e@e-v@v)]
                    rows.append(dict(geometry=g,object=meta['object'],method=meta['method'],
                                     strong=parts[0],weak=parts[1],outside=parts[2],
                                     strong_per_dim=parts[0]/k,weak_per_dim=parts[1]/(r-k),
                                     outside_per_dim=parts[2]/(len(e)-r),weak_fraction=parts[1]/(e@e)))
    with (tab/'residual.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n'); w.writeheader();w.writerows(rows)
    for g,m in sorted(set((q['geometry'],q['method']) for q in rows)):
        print(g,m,*[round(np.median([q[k] for q in rows if q['geometry']==g and q['method']==m]),5) for k in list(rows[0])[3:]])
if __name__=='__main__': analyse(sys.argv[1])
