"""Re-score the same predictions against two discretizations of the same specimen.

Does not import any optimization or parent scoring implementation. The 12^3 fit
and both reference arrays are treated as piecewise constant in physical space.
"""
import csv,json
from pathlib import Path
from time import perf_counter,process_time
import os,sys
import numpy as np
from itertools import product
from math import lcm
HERE=Path(__file__).resolve().parent
DATA=HERE.parents[1]/'.artifacts'/HERE.name
OUT=HERE/'results'
METHODS=['DBIM-LM','CIE-I','PS-CIE','Cayley','Port-Cayley']
BUDGETS=[('predictions','scores',''),('cpu5','cpu5','_cpu5'),('step4','step4','_step4')]
def save(name,rows):
    with (OUT/f'{name}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def norm(x):return np.sqrt(np.sum(abs(x)**2))
def rel(x,y):return norm(x-y)/norm(y)
def tile(x,m):
    assert m%x.shape[0]==0
    r=m//x.shape[0]
    return x.repeat(r,axis=0).repeat(r,axis=1).repeat(r,axis=2)
def moments(z,m):
    indices=np.floor((np.arange(m)+.5)*12/m).astype(int)
    repeats=np.arange(m)//(m//12)
    assert np.array_equal(repeats,indices)
    n=m//12
    return z.reshape(12,n,12,n,12,n).mean(axis=(1,3,5))
def score(p,mesh):
    f=mesh['x_fine']
    x=p['x'].reshape(12,12,12)
    m=lcm(12,len(f))
    z=tile(f,m)
    xbar=moments(z,m)
    a=tile(x,m); s=a>=.3;t=z>=.3
    out={'rel_l2':rel(x,xbar),'fine_rel_l2':rel(a,z),'iou_30':np.sum(s&t)/np.sum(s|t),
         'volume_ratio':np.sum(s)/np.sum(t),'floor':rel(tile(xbar,m),z)}
    # Orthogonal decomposition checks both the denominator and non-nested averaging.
    assert abs(out['fine_rel_l2']**2-out['floor']**2-(1-out['floor']**2)*out['rel_l2']**2)<2e-11
    for k in ['h1','h2']:
        y,h,b=(np.asarray(v,dtype=complex) for v in [p[k],mesh[k+'_70'],mesh[k+'_blank']])
        if k=='h2':
            i,j=np.triu_indices(4)
            y,h,b=(v[...,i,j] for v in (y,h,b))
        assert y.size=={'h1':768,'h2':240}[k]
        out[k+'_relative']=rel(y,h)
        out[k+'_contrast_relative']=rel(y-b,h-b)
    return out
def main():
    started=perf_counter();cpu=process_time()
    root=DATA/'synthetic'
    rows=[];pairs=[];diff=[]
    for folder,label,suffix in BUDGETS:
        seal=json.loads((root/f'sealed{suffix}.json').read_text())
        assert seal['complete'] and len(seal['files'])==40
        with (HERE/'synthetic'/f'{label}.csv').open() as handle:
            old=list(csv.DictReader(handle))
        assert len(old)==40
        for name in sorted({r['target'] for r in old}):
            assert len([t for t in old if t['target']==name])==5
            scores={}
            for grid,ref in [(24,Path('vault')),(32,Path('ref32/vault'))]:
                with np.load(DATA/'acquisition'/ref/(name+'.npz')) as mesh:
                    for method in METHODS:
                        with np.load(root/folder/(name+'_'+method+'.npz')) as p:
                            item=score(p,mesh)
                        rows.append(dict(target=name,budget=label,method=method,grid=grid,**item))
                        scores[method,grid]=item
                        if grid==24:
                            orig=next(t for t in old if t['method']==method and t['target']==name)
                            diff.extend(abs(float(orig[k])-v) for k,v in item.items() if k in orig and orig[k])
            for base,port in [('CIE-I','PS-CIE'),('Cayley','Port-Cayley')]:
                row=dict(target=name,budget=label,base=base,port=port)
                keys=['rel_l2','fine_rel_l2','iou_30','h1_contrast_relative','h2_contrast_relative']
                for grid in [24,32]:
                    delta=[scores[port,grid][k]-scores[base,grid][k] for k in keys]
                    row.update({k+'_'+str(grid):d for k,d in zip(keys,delta)})
                    row['joint_'+str(grid)]=int(all(delta[i]<0 for i in (0,3,4)))
                for k in keys:
                    row[k+'_flip']=int(row[k+'_24']*row[k+'_32']<0)
                pairs.append(row)
    assert len(rows)==240 and len(pairs)==48 and len(diff)>=840
    print('Maximum absolute discrepancy vs saved 24-grid scores',max(diff),'comparisons',len(diff))
    assert max(diff)<3e-6
    save('paired_mesh',rows);save('paired_mesh_change',pairs)
    report=dict(n_checks=len(diff),max24=max(diff),wall=perf_counter()-started,cpu=process_time()-cpu)
    (OUT/'mesh_replay.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
