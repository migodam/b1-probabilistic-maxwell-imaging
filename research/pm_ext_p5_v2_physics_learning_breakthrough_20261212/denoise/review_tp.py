"""Independent offline check from the Institut Fresnel files, without importing any prior scorer."""
from pathlib import Path
import csv,json,math,numpy as np,time
R=Path(__file__).resolve().parent
U=R.parent;S=U.parents[1]/'.artifacts';J=S/U.name
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def main():
    runs={'first':'fresnel_strict','repeat':'fresnel_clock'}
    for name in runs.values():
        for kind in ['primary_sealed','all_sealed']+(['clock_sealed'] if name=='fresnel_clock' else []):
            assert json.loads((J/name/(kind+'.json')).read_text())
    compare=read(U/'fresnel_clock/primary_compare.csv')
    data=[]
    for obj,tgt in [('TwoCubes','target-01'),('CubeSpheres','target-03')]:
        t,c=time.perf_counter(),time.process_time()
        raw=S/'port_maxwell_gpu_fresnel_20261207/raw'/(obj+'_TP.exp')
        observed={}
        with raw.open() as f:
            for record in f:
                fields=record.split()
                if not fields:continue
                assert len(fields)==10
                x,theta,r,freq=map(float,fields[:4])
                mhz=round(1000*freq)
                if mhz not in (7500,7750,8000):continue
                key=(mhz,round(x)%360,round(theta),round(r)%360,1)
                assert key not in observed and abs(1000*freq-mhz)<1e-6
                observed[key]=complex(float(fields[8]),float(fields[9]))
        assert len(observed)==6561
        for instance,folder in runs.items():
            v=next(r for r in compare if r['instance']==instance and r['target']==obj)
            assert v['all_eligible']=='True'
            for arm in ('C','B','D'):
                with np.load(J/folder/tgt/arm/'primary.npz') as p:
                    keys=list(map(tuple,p['keys'].astype(int)))
                    assert len(keys)==6561 and set(keys)==set(observed)
                    sums=[]
                    for band in (7500,7750,8000):
                        pairs=[(observed[k],w) for k,w in zip(keys,p['waveform']) if k[0]==band]
                        assert len(pairs)==2187
                        sums.append((math.fsum(abs(r-w)**2 for r,w in pairs),math.fsum(abs(r)**2 for r,w in pairs)))
                pooled=math.sqrt(math.fsum(a for a,b in sums)/math.fsum(b for a,b in sums))
                gap=abs(pooled-float(v[arm+'_own_tp']))
                assert gap<5e-13
                data.append(dict(instance=instance,target=obj,arm=arm,count=len(keys),relative=pooled,
                      absolute_difference=gap,**{'tp_'+str(k):math.sqrt(a/b) for k,(a,b) in zip([7500,7750,8000],sums)}))
        time.sleep(max(0.,(time.process_time()-c)/.28-(time.perf_counter()-t)))
    print(len(data),'primary TP scores, max difference',max(r['absolute_difference'] for r in data))
    with (R/'evidence/tp_review.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(data[0]),lineterminator='\n')
        w.writeheader();w.writerows(data)
if __name__=='__main__':main()
