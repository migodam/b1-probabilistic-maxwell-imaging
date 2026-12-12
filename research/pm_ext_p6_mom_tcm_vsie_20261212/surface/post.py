"""Post-scoring radius and grid registration controls, no endpoint revisions."""
import numpy as np
from pmchwt import Surface
from volume import Voxel, occupancy, bins, SIDE3
from fit import DATA, LEGAL, Cost, load, write_table, L, N
from audit import SCORE, REL


def main():
    cases=[]
    out={}
    for f in sorted(LEGAL.glob('mie_test_*_free.npz')):
        t=Cost()
        q=load(SCORE/f.name)
        truth=np.r_[q['radius'],q['eps'].real,q['eps'].imag,q['center']]
        ref=q['target_clean']
        op=Voxel(q,N,truth[0])
        w,err=op.solve(complex(q['eps']),truth[3:])
        cnt=op.dof//3
        h=SIDE3/N
        rv=(3*cnt*h**3/(4*np.pi))**(1/3)
        candidate=[r for r in bins(N) if occupancy(N,r,np.zeros(3)).sum()==cnt]
        assert len(candidate)==1
        rq=candidate[0]
        pm=Surface(q,L)
        exact_vol=pm.evaluate(np.r_[rv,truth[1:]],full=True)[0]
        quantized=pm.evaluate(np.r_[rq,truth[1:]],full=True)[0]
        cases.append(dict(id=f.stem,exact_r=truth[0],occupied=cnt,centered_radius=rq,
                          equal_volume_r=rv,fft_res=err,moving_fft_rel=REL(w,ref),
                          quantized_rel=REL(quantized,ref),equal_volume_rel=REL(exact_vol,ref),
                          fft_vs_equal_volume=REL(w,exact_vol), **t.read()))
        out[f.stem+'_moving_fft']=w
        out[f.stem+'_equal_volume']=exact_vol
        out[f.stem+'_quantized']=quantized
    write_table(DATA/'post.csv',cases)
    np.savez_compressed(DATA/'post_waves.npz',**out)


if __name__=='__main__':
    main()
