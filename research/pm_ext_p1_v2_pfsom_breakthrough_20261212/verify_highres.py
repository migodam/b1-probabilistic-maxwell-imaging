"""Read-only independent material, field and time calculations from sealed A arrays.

Uses the companion vault only in offline evaluation. No solver imports and no
basis selection. For each full or truncated prefix, check the disjoint physical
quantities used in the comparison against the primary scoring table.
"""
from pathlib import Path
import csv,json
import numpy as np
D=Path(__file__).resolve().parent
R=D.parents[1]/'.artifacts'
CACHE=R/D.name/'highres'
E=D/'highres'/'evidence'
def error(a,b):
    return np.linalg.norm(np.ravel(a)-np.ravel(b))/np.linalg.norm(np.ravel(b))
def main():
    seal=json.loads((CACHE/'sealed_predictions.json').read_text())
    assert seal['complete'] and len(seal['files'])==62 and len(seal['pairs'])==22
    extra=json.loads((CACHE/'extend_seal.json').read_text())
    assert extra['complete'] and extra['primary_files']==62 and len(extra['files'])==14
    paths=set(seal['files'])
    with (E/'metrics.csv').open() as f:
        rows=list(csv.DictReader(f))
    keys={(x['case'],x['method'],x['budget']):x for x in rows}
    assert len(keys)==len(rows)==3*len(paths)
    with (E/'wall_metrics.csv').open() as f:
        ext=list(csv.DictReader(f))
    assert len(ext)==54
    keys.update({(r['case'],r['method'],'extended'):r for r in ext})
    assert len(keys)==len(rows)+len(ext)
    peak={};tot=0;checked=set()
    for path in sorted(paths):
        with np.load(CACHE/path,allow_pickle=False) as pred:
            meta=json.loads(str(pred['meta']))
            x=pred['x_path'];tt=np.array([r['seconds'] for r in meta['points']])
            q=meta['input'];snr=q['snr']
            assert len(tt)==len(x) and 0<=np.min(x)<=np.max(x)<=q['upper']+1e-10
            base=(R/'pm_ext_p2_v2_highcontrast_fixedpoint_20261212'/'acquisition'
                  if q['high'] else R/'port_maxwell_highres_3d_benchmark_20261211')
            with np.load(base/'vault'/(q['target']+'.npz'),allow_pickle=False) as z:
                ref=z['x_projected'].reshape(12,12,12);fine=z['x_fine'].reshape(24,24,24)
                blocks=(fine>0).reshape(12,2,12,2,12,2)
                bg=~blocks.any((1,3,5));inside=blocks.all((1,3,5))
                budgets=[('short',48.),('long',300.),('full',np.inf)]
                if (meta['run_id'],meta['method'],'extended') in keys:
                    budgets.append(('extended',300.))
                for label,cap in budgets:
                    row=keys[meta['run_id'],meta['method'],label]
                    sel=int(np.count_nonzero(tt<=cap))-1
                    end=meta['seconds']
                    name_ext='extend/'+Path(path).name
                    if label=='extended' and name_ext in extra['files']:
                        with np.load(CACHE/name_ext,allow_pickle=False) as supp:
                            m=json.loads(str(supp['meta']))
                            u=np.array([pt['seconds'] for pt in m['points']])
                            last=int(np.flatnonzero(u<=cap)[-1])
                            assert last==m['selected'] and np.array_equal(x[-1],supp['x_path'][0])
                            assert np.array_equal(supp['x_path'][last],supp['x'])
                            assert 0<=np.min(supp['x_path'])<=np.max(supp['x_path'])<=q['upper']+1e-10
                            sel=len(tt)-1+last
                            y=supp['x'].reshape(ref.shape)
                            secs=u[last];end=m['seconds']
                            waves={k:supp[k] for k in ('h1','h2')}
                            checked.add(name_ext)
                    else:
                        if sel>=0:
                            t,=np.flatnonzero(pred['unique']==sel)
                            y=x[sel].reshape(ref.shape)
                            secs=tt[sel]
                            waves={k:pred[k][t] for k in ('h1','h2')}
                    assert sel==int(row['selected_index'])
                    assert (sel>=0)==(row['eligible'].lower()=='true')
                    if sel<0:continue
                    mask=np.kron(y,np.ones((2,2,2)))>=.30
                    true_mask=fine>=.30
                    calc=dict(rel_l2=error(y,ref),seconds=secs,
                          background_rms=np.sqrt(np.mean((y[bg]-ref[bg])**2)),
                          iou_30=(mask&true_mask).sum()/(mask|true_mask).sum(),
                          wall_total=end,realized_wall=min(end,cap))
                    if inside.any():calc['target_interior_rel_l2']=error(y[inside],ref[inside])
                    for name in ['h1','h2']:
                        f=lambda a:a[...,*np.triu_indices(4)] if name=='h2' else a
                        est=f(waves[name]); blank=f(z[name+'_blank'])
                        for suffix,field in [('clean','clean_contrast_relative'),(str(snr),'contrast_relative')]:
                            calc[name+'_'+field]=error(est-blank,f(z[name+'_'+suffix])-blank)
                    for code in ['detectable','weak','numerical_null']:
                        k='x_'+code+'_over_truth'
                        calc[k]=float(row['x_'+code+'_square'])/np.sum(ref*ref)
                    calc['rel_l2_squared']=calc['rel_l2']**2
                    for key,val in calc.items():
                        fixed=(sum(calc['x_'+k+'_over_truth'] for k in ['detectable','weak','numerical_null'])
                               if key=='rel_l2_squared' else float(row[key]))
                        gap=abs(val-fixed)
                        if not np.isfinite(gap) or gap>1e-8*max(1,abs(fixed)):
                            raise ArithmeticError((path,label,key,val,fixed))
                        peak[key]=max(peak.get(key,0.),gap)
                    tot+=1
    assert checked==set(extra['files'])
    print(json.dumps(dict(trajectories=len(paths),extra=len(checked),budgets=len(keys),eligible=tot,
                          max_abs_error=peak),indent=2,ensure_ascii=False))
if __name__=='__main__':main()
