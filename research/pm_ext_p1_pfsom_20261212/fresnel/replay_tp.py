"""Offline-only paired 48³ score, direct indexing of official complex TP fields."""
from score import check_seals
from contract import OLD,HERE,OUT,TARGETS,HI,METHODS,np
import csv

def main():
    check_seals()
    folder=HERE/'evidence'
    primary={(r['target'],r['method']):float(r['out_tp_48']) for r in csv.DictReader((folder/'main.csv').open())}
    assert len(list(csv.DictReader((folder/'t4_check.csv').open())))==18
    points=[]
    for case,label in zip(TARGETS,['TwoCubes','CubeSpheres']):
        raw=np.loadtxt(OLD/'raw'/(label+'_TP.exp'))
        valid=raw[np.isin(np.rint(raw[:,3]*1000),HI)]
        mapping={(round(t[3]*1000),round(t[0])%360,round(t[1]),round(t[2])%360,1):
                 complex(t[8],t[9]) for t in valid}
        assert len(mapping)==len(valid)==6561
        for method in METHODS:
            data=OUT/'main'/case/method
            with np.load(data/'prediction48.npz',allow_pickle=False) as z:
                reference=dict(zip(map(tuple,z['keys']),z['waveform']))
            secondary={}
            for f in HI:
                with np.load(OUT/'t4'/f'{case}_{method}_{f}.npz',allow_pickle=False) as z:
                    secondary.update(zip(map(tuple,z['keys']),z['waveform']))
            assert set(reference)==set(secondary)==set(mapping)
            y=np.asarray(list(mapping.values()))
            ref,cuda=[np.asarray([a[k] for k in mapping]) for a in (reference,secondary)]
            norm=np.linalg.norm
            c,t=norm(ref-y)/norm(y),norm(cuda-y)/norm(y)
            shift=norm(ref-cuda)/norm(y)
            gap=abs(c-primary[label,method])
            assert gap<1.e-12 and abs(t-c)<=shift+1.e-13
            points.append(dict(target=label,method=method,n=len(y),cpu=c,t4=t,
                               abs_error_shift=abs(t-c),wave_shift_over_observed=shift,
                               official_replay_difference=gap))
    with (folder/'t4_scores.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=points[0])
        w.writeheader()
        w.writerows(points)

if __name__=='__main__':main()
