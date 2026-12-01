"""Verify saved illumination aliases, noise energy, analytic shell and clean angular smoothness."""
from pathlib import Path
import argparse
import csv
import numpy as np


def periodic_weights(train, held):
    """Cardinal interpolant w.r.t. the uniform full-circle training grid."""
    omega=np.fft.fftfreq(len(train),1/len(train))
    return (np.exp(1j*(held[:,None]-train[0])*omega) @
            np.exp(-1j*omega[:,None]*(train[None,:]-train[0])))/len(train)


def rel(y, truth):
    return np.linalg.norm(y-truth)/np.linalg.norm(truth)


def run(artifact):
    local=Path(__file__).resolve().parent
    modal=np.load(local/'astra_modal_fields.npz')
    port_rows,noise_rows=[],[]
    for path in sorted((artifact/'logs').glob('tm*.json')):
        cid=path.stem
        with np.load(artifact/'truth'/f'{cid}.npz') as truth, np.load(artifact/'heldout'/f'{cid}.npz') as held:
            clean, theta=truth['Y_clean'],truth['tx_angles']
            d=float(truth['diameter_wavelengths'])
            it,ir=held['tx_held_angles'],held['rx_held_angles']
            wt,wr=periodic_weights(theta,it),periodic_weights(theta,ir)
            row=dict(case=cid,D=d,angles=len(theta),two_ka=2*np.pi*d,
                     source_offset_rel=rel(wt@clean,held['Y_tx']),
                     receiver_offset_rel=rel(clean@wr.T,held['Y_rx']),
                     double_offset_rel=rel(wt@clean@wr.T,held['Y_both']),
                     minimum_angle_separation_rad=min(np.min(np.abs(theta[:,None]-it)),np.min(np.abs(theta[:,None]-ir))))
            key=f'tm01_{d:g}_reference'
            if cid.startswith('tm01') and key in modal:
                row['Mie_full']=rel(clean,modal[key])
            else:
                row['Mie_full']=None
            port_rows.append(row)
            for aperture,count in ((360,80),(180,40),(90,20)):
                ix=np.flatnonzero(abs(theta)<np.deg2rad(aperture/2))
                base=clean[np.ix_(ix,ix)]
                for noise in (1,10,25):
                    oid=f'{cid}__a{aperture}__n{noise:02d}'
                    with np.load(artifact/'online'/f'{oid}.npz') as record:
                        noise_rows.append(dict(id=oid,channels=base.size,angle_count_ok=len(ix)==count,
                                               tx_order_ok=np.array_equal(record['tx_angles'],theta[ix]),
                                               rx_order_ok=np.array_equal(record['rx_angles'],theta[ix]),
                                               measured_over_declared_energy=np.linalg.norm(record['Y']-base)/record['radius'],
                                               sigma_ratio=record['sigma']*np.sqrt(base.size)/record['radius']))
    for label,rows in [('ports',port_rows),('noise',noise_rows)]:
        if rows:
            with (local/f'astra_saved_{label}.csv').open('w') as out:
                writer=csv.DictWriter(out,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact',type=Path,default=Path(__file__).resolve().parents[2]/'.artifacts/tm_information_boundary_20261202')
    run(parser.parse_args().artifact)
