"""Direct archive reread. No imports from the solvers or the benchmark scorer."""
import csv,json,time
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
E=D/'evidence'
S=D.parents[2]/'.artifacts'
J=S/D.parent.name
H=S/'port_maxwell_highres_3d_benchmark_20261211'
R=J/D.name
def rel(a,b):
    return np.sqrt(np.sum((a-b)**2)/np.sum(b**2))
def iou(a,b):
    left,right=a>=.30,b>=.30
    return (left & right).sum()/(left | right).sum()
def mean_grid(u):
    return sum(u[i::2,j::2,k::2] for i in range(2) for j in range(2) for k in range(2))/8
def read(row):
    g,t,d,a=(row[k] for k in ('group','target','snr','arm'))
    if a in ('M','M40'):
        p=R/'parent_gpu'/(t+'_'+d)/'predictions'/f'{t}_{d}_pm_one_stage.npz'
        index=1 if a=='M' else 0
        with np.load(p) as z:
            x=z['x'][index]
            return x,np.repeat(np.repeat(x,2,0),2,1).repeat(2,2),z['h1'][index],z['h2'][index]
    i=names.index(t) if g=='old' else int(t[-2:])
    folder=R/'results'/g
    with np.load(folder/f"{g}{i:02}_{d}_{a.split('_')[-1]}.npz") as z:
        return tuple(z['end_'+k] for k in ['x','material','h1','h2'])
names=['four_cubes','eccentric_core_shell','hollow_cube','two_cubes','crossed_bars','graded_shell']
def main():
    for key in ['seal','parent_seal']:
        assert json.loads((E/f'{key}.json').read_text())['complete']
    rows=list(csv.DictReader((E/'scores.csv').open()))
    start,cpu_start=time.monotonic(),time.process_time()
    results=[]
    for r in rows:
        g,t,d,a=(r[k] for k in ('group','target','snr','arm'))
        base=H if g=='old' else J/'contrast_panel'
        with np.load(base/'vault'/f'{t}.npz') as z:
            x,m,h1,h2=read(r)
            assert np.max(abs(mean_grid(m)-x))<1.e-11
            f=z['x_fine']
            repeated=np.repeat(np.repeat(x,2,0),2,1).repeat(2,2)
            v=dict(rel_l2=rel(x,z['x_projected']),iou_30=iou(repeated,f),native_l2=rel(m,f),native_iou=iou(m,f))
            for label,h,n in [('h1',h1,768),('h2',h2,240)]:
                q=h-z[label+'_'+d]
                if label=='h2':q=q[:,*np.triu_indices(4)]
                assert q.size==n
                v[label+'_sigma']=np.sqrt(np.sum(q.real*q.real+q.imag*q.imag)/(n*2))/float(z[label+'_sigma_'+d])
            if g=='strong':
                air=z['void_fraction']==1.0
                core=z['core_fraction']>=.5
                mask=air if air.any() else core
                v['feature_mean']=m[mask].mean()
                v['feature_mae']=np.mean(abs((m-f)[mask]))
                if air.any():v['air_fill']=np.sum(air&(m>=.30))
                else:v['symmetric_core_iou']=np.sum((f>=3.9)&(m>=3.9))/np.sum((f>=3.9)|(m>=3.9))
            if t=='eccentric_core_shell':
                v['core_mean']=m[f>3.9].mean()
                v['core_iou']=((f>3.9)&(m>=2.95)).sum()/((f>3.9)|(m>=2.95)).sum()
            v['joint4']=int(v['rel_l2']<=.3 and v['iou_30']>=.7 and v['h1_sigma']<=9 and v['h2_sigma']<=12)
            conflict=max(abs(float(r[k])-w) for k,w in v.items())
            results.append(dict(target=t,snr=d,arm=a,max_difference=conflict,**v))
        lag=(time.process_time()-cpu_start)/.25-(time.monotonic()-start)
        if lag>.03:time.sleep(lag)
    maximum=max(x['max_difference'] for x in results)
    assert len(results)==144 and maximum<1.e-9,maximum
    print('reviewed',len(results),'max difference',maximum)
    with (E/'open_review.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in results for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(results)
if __name__=='__main__':main()
