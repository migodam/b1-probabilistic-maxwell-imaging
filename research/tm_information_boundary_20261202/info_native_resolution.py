"""Fixed-outside regional ranks on the same grid scale as the inverse material."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiment_io import (
    APERTURES, ARTIFACT, HERE, NOISES, SIZES, SPECIMENS,
    angular_indices, load_observation, obs_id, prefix, save_arrays, write_csv,
)
from info_spectrum import build_information_columns, values_of


def calc(job):
    artifact, out, specimen, size, amp = job
    case = prefix(specimen,size)
    source = artifact / "truth" / f"{case}.npz"
    if not source.is_file():
        return []
    obs = load_observation(artifact, obs_id(specimen,size,360,1))
    side = obs.inverse_side
    rows, spectra = [], {}
    with np.load(source) as truth:
        # Process one block at a time. This computes exact SVD singular values
        # for the declared coarse tiles using all fine truth fields and ports.
        for region in ("strong","weak","cavity"):
            if not np.any(truth[region]):
                continue
            jac, _, cells, weights = build_information_columns(truth,side,(region,))
            tx, rx = truth["tx_angles"], truth["rx_angles"]
            for aperture in APERTURES:
                key = obs_id(specimen,size,aperture,1)
                observation = load_observation(artifact,key)
                ix, iy = angular_indices(tx,observation.tx), angular_indices(rx,observation.rx)
                j = jac[ix][:,iy].reshape(-1,len(cells))
                raw_sv = values_of(j.real.T@j.real + j.imag.T@j.imag)
                for noise in NOISES:
                    identifier = obs_id(specimen,size,aperture,noise)
                    sigma = load_observation(artifact,identifier).sigma
                    snr = raw_sv * (amp*np.sqrt(2)/sigma)
                    spectra[f"a{aperture}_n{noise:02d}_{region}"] = snr
                    rows.append(dict(obs_id=identifier,specimen=specimen,size=size,aperture=aperture,
                                     noise_pct=noise,region=region,tile_side=side,n_tiles=len(cells),
                                     retained_area=float(weights.sum()),unit_rms=amp,
                                     visible_fixed=int(np.sum(snr>1)),peak_snr=float(snr[0])))
    save_arrays(out/f"{case}__native_fixed_rank.npz",**spectra)
    print(case,side,flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact",type=type(ARTIFACT),default=ARTIFACT)
    parser.add_argument("--out",type=type(HERE),default=HERE/"results/info")
    parser.add_argument("--jobs",type=int,default=1)
    parser.add_argument("--amp",type=float,default=.10)
    args=parser.parse_args()
    jobs=[(args.artifact,args.out,s,d,args.amp) for s in SPECIMENS for d in SIZES]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows=sum(pool.map(calc,jobs),[])
    write_csv(args.out/"regional_native_fixed.csv",rows)


if __name__=="__main__":
    main()
