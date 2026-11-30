"""Measure ROI illumination and receiving spans of the pressure acquisition."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import linalg

from synthetic_forward import ROOT_ENTROPY,ROLES,make_acquisition


def coverage(matrix,reference):
    u,s,_=linalg.svd(matrix,full_matrices=False,check_finite=False)
    keep=s>1e-8*s[0]
    projected=u[:,keep].conj().T@reference
    denominator=np.linalg.norm(reference)**2
    return float(np.linalg.norm(projected)**2/denominator),int(keep.sum())


def measure():
    rows=[]
    for index in (0,6):
        for number,electrical in enumerate((6.,8.)):
            rng=np.random.default_rng(np.random.SeedSequence([ROOT_ENTROPY,ROLES["pressure"],index,number,91]))
            rotation=rng.uniform(-np.pi/3,np.pi/3)
            B_dense,S_dense,*_=make_acquisition(64,electrical,"full",rng,tx=144,rx=144,rotate=rotation)
            for topology in ("full","half"):
                for tx,rx in ((12,24),(48,72)):
                    B,S,*_=make_acquisition(64,electrical,topology,rng,tx=tx,rx=rx,rotate=rotation)
                    source,source_rank=coverage(B,B_dense)
                    receive,receive_rank=coverage(S.T,S_dense.T)
                    rows.append(dict(geometry_index=index,lambda_span=electrical,rot_radians=rotation,
                                     array=topology,tx=tx,rx=rx,source_span_fraction=source,
                                     receiver_span_fraction=receive,source_rank=source_rank,
                                     receiver_rank=receive_rank))
    return dict(scope="64x64 ROI geometry versus 144 uniform full-circle directions",
                truth_read=False,rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.write_text(json.dumps(measure(),indent=2)+"\n")
