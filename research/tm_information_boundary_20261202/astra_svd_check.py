"""Direct real SVD independent of Gram-matrix subtraction, on 90-degree 25% records."""
from pathlib import Path
import csv
import numpy as np
from scipy.linalg import svd


def run():
    local=Path(__file__).resolve().parent
    artifact=local.parents[1]/'.artifacts/tm_information_boundary_20261202'
    rows=[]
    for path in sorted((local/'results/info').glob('*__tiles12.npz')):
        cid=path.stem.split('__tiles')[0]
        with np.load(artifact/'truth'/f'{cid}.npz') as truth, np.load(artifact/'online'/f'{cid}__a90__n25.npz') as online:
            side=int(truth['side'])
            txid,rxid=online['tx_ids'],online['rx_ids']
            tx=truth['tx_total'][:,txid]
            rx=truth['rx_total'][:,rxid]
            scaled=truth['coeff']*(1+1j*truth['loss'])*.10*np.sqrt(2)/online['sigma']
            axis=(np.arange(side)+.5)*12//side
            tiles=(12*axis[:,None]+axis).ravel()
            jcols,names=[],[]
            for region in ('strong','weak','cavity','background'):
                fr=truth[region].ravel()
                for tile in np.unique(tiles):
                    ix=np.flatnonzero((tiles==tile)&(fr>0))
                    area=fr[ix].sum()
                    if area<1:
                        continue
                    val=np.einsum('jt,jr,j->tr',tx[ix],rx[ix],fr[ix],optimize=True)
                    z=(scaled*np.sqrt(fr.sum()/area)*val).ravel()
                    jcols.append(np.r_[z.real,z.imag])
                    names.append(region)
        a=np.array(jcols).T
        names=np.array(names)
        with np.load(path) as saved:
            for region in np.unique(names):
                target=a[:,names==region]; other=a[:,names!=region]
                u,s,_=svd(other,full_matrices=False)
                visible=u[:,s>1]
                reduced=target-visible@(visible.T@target)
                for label,mat in [('fixed',target),('conditional',reduced)]:
                    spectrum=svd(mat,compute_uv=False)
                    reference=saved[f'a90_n25_{region}_{label}']
                    rows.append(dict(case=cid,region=region,spectrum=label,tile_cols=mat.shape[1],
                                     computed_rank=int(np.sum(spectrum>1)),archived_rank=int(np.sum(reference>1)),
                                     peak=spectrum[0],relative_max_abs=np.max(abs(spectrum-reference))/max(reference[0],1e-30)))
    if rows:
        with (local/'astra_svd_direct.csv').open('w') as out:
            writer=csv.DictWriter(out,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    run()
