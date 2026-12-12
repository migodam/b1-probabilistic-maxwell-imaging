"""Fresh pass over proposal tensors. Do the ten equalities survive to the audited volume?"""
from pathlib import Path
import numpy as np,json,time,csv
D=Path(__file__).resolve().parent
U=D.parent
J=D.parents[2]/'.artifacts'/U.name/'fresnel_moments'
def main():
    for dr in ('forward','reverse'):
        assert json.loads((J/dr/'clock_sealed.json').read_text())
    fields=list(csv.DictReader((U/'fresnel_moments/drift.csv').open()))
    rows=[];start,cpu=time.perf_counter(),time.process_time()
    xyz=(np.indices((24,)*3).reshape(3,-1).T-11.5)/12.
    p,q=np.triu_indices(3)
    H=np.column_stack((np.ones(len(xyz)),xyz,xyz[:,p]*xyz[:,q]))
    for case in fields:
        if case['stage']!='projected':continue
        item={k:case[k] for k in ('instance','target','arm','source','accepted')}
        name={'TwoCubes':'target-01','CubeSpheres':'target-03'}[case['target']]
        rel=J/item['instance']/name/item['arm']
        with np.load(rel/item['source']) as z:
            candidates={k:z[k].ravel() for k in z.files}
        r=candidates['z'];mass=sum(r[r>0.])
        m=r>0.;origin=np.average(xyz[m],axis=0,weights=r[m])
        assert np.all(candidates['projected'][~m]==0.)
        err=np.clip(candidates['fraction'][m]+H[m]@candidates['dual'],0,7)-candidates['projected'][m]
        item['kkt']=float(np.max(abs(err)))
        assert item['kkt']<1.e-9
        candidates['clipped']=np.clip(candidates['filtered'],0,7)
        if case['accepted']=='True':
            with np.load(rel/('step%02d.npz'%int(case['accepted_step']))) as step:
                assert np.array_equal(candidates['trial'],step['x'].ravel())
        for key in ('fraction','projected','filtered','clipped','trial'):
            v=candidates[key]
            ix=(r!=0.) | (v!=0.)
            delta=np.einsum('n,nk->k',(v-r)[ix],H[ix])/max(1.,mass)
            bary=np.average(xyz[ix],axis=0,weights=v[ix])
            distance=80*np.linalg.norm(origin-bary)
            item[key+'_mm']=distance;item[key+'_max']=max(abs(delta))
            ref,=[t for t in fields if t['stage']==key and all(t[j]==item[j] for j in ('instance','target','arm','source'))]
            assert abs(float(ref['maximum'])-max(abs(delta)))<1.e-11
            assert abs(float(ref['centroid_shift_mm'])-distance)<1.e-8
        assert item['projected_max']<1.e-10
        rows.append(item)
        lag=(time.process_time()-cpu)/.23-(time.perf_counter()-start)
        if lag>.05:time.sleep(lag)
    assert len(rows)==53
    with (D/'evidence/tp_projection.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    for arm in ('B','D'):
        vals=[q for q in rows if q['arm']==arm and q['accepted']=='True']
        print(arm,len(vals),[round(float(np.median([q[k+'_mm'] for q in vals])),8) for k in ('fraction','projected','filtered','clipped','trial')])
    print('all',len(rows),'kkt',max(q['kkt'] for q in rows),'max moment',max(q['projected_max'] for q in rows))
if __name__=='__main__':main()
