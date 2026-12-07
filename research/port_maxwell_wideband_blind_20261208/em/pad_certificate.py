"""Evaluate an exactly realizable matched passive readout of the two-model 3D control."""

import argparse
import json
from pathlib import Path

import numpy as np

from blind_models import SIGMA, make_array, select_array, upper_indices
from pec_vie import gate, part_hermitian


HERE=Path(__file__).resolve().parent


def read(path, wave_key):
    with np.load(path,allow_pickle=False) as data:
        return data[wave_key],data["drop_feedback"], data["z"]+data["dz"]


def measure(methods,t):
    use=select_array(make_array(.025),"T100")
    arrays=o=abs(t)**2
    records=[]
    for label,(coarse,fine) in methods.items():
        cw,cd,cz=coarse
        fw,fd,fz=fine
        states=[]
        for load_id in range(len(cw)):
            for mode in ("co","cross"):
                mask=upper_indices(use,"T100",group=mode)
                grid=(cw[load_id]-fw[load_id])*o
                drop=(cd[load_id]-cw[load_id])*o
                results=gate(grid,drop,mask,SIGMA)
                wr=fw[load_id][mask]*o
                fr=(fd[load_id]-fw[load_id])[mask]*o
                levels=dict(fine_omission_sigma=float(np.linalg.norm(fr)/np.sqrt(len(fr))/SIGMA),
                            received_raw_rms=float(np.sqrt(np.mean(abs(wr)**2))),
                            received_raw_snr_db=float(20*np.log10(np.sqrt(np.mean(abs(wr)**2))/SIGMA)))
                states.append(dict(load_state=load_id,mode=mode,**results,**levels))
        records.append(dict(contrast=label,groups=states,
                            minimum_loaded_impedance_hermitian_eigenvalue=float(min(
                                np.linalg.eigvalsh(part_hermitian(cz))[0],np.linalg.eigvalsh(part_hermitian(fz))[0])),
                            largest_padded_scattering_norm=float(o*max(np.max(np.linalg.svd(cw,compute_uv=False)),
                                                                       np.max(np.linalg.svd(fw,compute_uv=False))))))
    return records


def run(dest):
    old = HERE/"dev_quadrants/spectral_n26_gap0.025_T100.npz"
    new = HERE/"dev_quadrants_high/spectral_surface_n36_gap0.025_T100.npz"
    f3 = HERE/"fem/dev0_gap025_p23.npz"
    f4 = HERE/"fem/dev0_gap025_p24.npz"
    methods = {"FEM_p23_to_p24": (read(f3,"full"),read(f4,"full")),
               "spectral_26_to_36": (read(old,"waves"),read(new,"waves")),
               "independent_p24_vs_36": (read(f4,"full"),read(new,"waves"))}
    raw=measure(methods,1.)
    upper=max(row["grid_sigma"] for rec in raw for row in rec["groups"])
    lower=min(row["fine_omission_sigma"] for rec in raw for row in rec["groups"] if row["mode"]=="cross")
    t=.75
    pad=measure(methods,t)
    max_grid=max(row["grid_sigma"] for rec in pad for row in rec["groups"])
    min_gap=min(row["fine_omission_sigma"] for rec in pad for row in rec["groups"] if row["mode"]=="cross")
    max_waves=max(rec["largest_padded_scattering_norm"] for rec in pad)
    assert max_grid <= .25 and min_gap >= 10 and max_waves<1
    outcome=dict(reader_amplitude_transmission=t, power_wave_reflection_factor=t*t,
                 thermal_noise_complex_rms_at_receiver=SIGMA, strict_pad_passivity_slack=1.-t,
                 feasible_passive_amplitudes=[float(np.sqrt(10/lower)),float(np.sqrt(.25/upper))],
                 maximum_padded_grid_sigma=max_grid,minimum_padded_cross_omission_sigma=min_gap,
                 raw=raw,padded=pad)
    dest.write_text(json.dumps(outcome,indent=2)+"\n")
    print(json.dumps({k:v for k,v in outcome.items() if k not in ("raw","padded")},indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"pad_certificate.json")
    args=parser.parse_args()
    run(args.out)
