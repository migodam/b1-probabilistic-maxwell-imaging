"""Independent numerical and key-join checks, with optional original IOP data.

Never use this module for fitting. Only aggregate residuals leave the scoring area.
"""
from pathlib import Path
import argparse, csv, json
import numpy as np
HERE=Path(__file__).resolve().parent
ART=HERE.parents[1]/'.artifacts'
OUT=HERE/'results'
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def evidence():
    out={}
    ref=rows(OUT/'reference_check.csv')
    assert len(ref)==1350 and len(set(tuple(r[k] for k in ('kind','q','y','chi','code')) for r in ref))==1350
    for k in ['excitation_rel','field_rel','current_rel','port_rel','pr_rel','cie_rel']:
        out[k]=max(float(r[k]) for r in ref)
        assert out[k]<1e-10
    ms=rows(OUT/'modal_spectrum.csv')
    assert len(ms)==450
    for r in ms:
        if r['kind']=='mixed':continue
        x=float(r['chi']); y=float(r['y']); d=.5/float(r['q'])
        g=.05/(d+(.16*y/(1+.25*y) if r['kind']=='bright' else 0.))
        for key,v in dict(norm_g=g,born=x*g,cie=x*np.hypot(.6,g)/(1+.6*x)).items():
            np.testing.assert_allclose(float(r[key]),v,atol=2e-10,rtol=2e-12)
    tr=rows(OUT/'inverse_trace.csv')
    assert all(r['direct_res'] and float(r['direct_res'])<1e-9 for r in tr)
    assert all(r['original_res'] for r in tr if r['arm']=='direct' or r['loaded_res'] and float(r['loaded_res'])<1e-9)
    bounds=rows(OUT/'t4_certified.csv')
    ends=rows(OUT/'t4_endpoint.csv')
    key=lambda r:(r['name'],r['mhz'],r['beta'])
    by_key={key(r):r for r in bounds}
    assert len(by_key)==52==len(ends) and set(by_key)==set(map(key,ends))
    for t in bounds:
        assert float(t['majorant'])>float(t['base']) and float(t['schur_max'])<1
        assert 0<float(t['bound'])<1 and float(t['bound'])==min(float(t['majorant']),float(t['pad']))
    ritz=[r for r in ends if r['ritz']]
    assert len(ritz)==8 and all(float(r['ritz'])<float(by_key[key(r)]['bound']) for r in ritz)
    out.update(certificates=len(bounds),max_bound=max(float(t['bound']) for t in bounds),
        max_ritz_res=max(float(r[k]) for r in ritz for k in ['res0','res1']),
        max_ritz_spread=max(float(r['spread']) for r in ritz))
    assert out['max_ritz_res']<1e-7 and out['max_ritz_spread']<1e-6
    pairs=rows(OUT/'paired_mesh_change.csv')
    assert len(pairs)==48
    out['joint_flips']=[dict(target=r['target'],budget=r['budget'],base=r['base']) for r in pairs if r['joint_24']!=r['joint_32']]
    return out
def measured():
    results=rows(HERE/'fresnel/evidence/summary.csv')
    assert len(results)==14
    err=[];n=0
    pack=lambda k:np.ascontiguousarray(k,dtype=np.int64).view('V40').ravel()
    for name,obj in [('TwoCubes','target-01'),('CubeSpheres','target-03')]:
        with np.load(ART/'port_maxwell_gpu_fresnel_20261207/scorer_raw'/(obj+'_held.npz')) as z:
            hkeys=z['keys'];truth=z['iop_scatter'];group=z['group']
        assert len(np.unique(pack(hkeys)))==len(truth)
        for row in results:
            if row['target']!=name:continue
            with np.load(ART/HERE.name/'fresnel'/obj/row['arm']/'prediction.npz') as f:
                pk=f['keys'];w=f['waveform']
            assert len(np.unique(pack(pk)))==len(w)
            idx=np.argsort(pack(pk))
            at=idx[np.searchsorted(pack(pk)[idx],pack(hkeys))]
            assert np.array_equal(pk[at],hkeys)
            for g in np.unique(group):
                use=group==g
                assert use.sum()==int(row[g+'_n'])
                delta=w[at[use]]-truth[use]
                value=np.sqrt(np.sum(abs(delta)**2)/np.sum(abs(truth[use])**2))
                err.append(abs(value-float(row[g+'_rel'])))
                n+=int(use.sum())
    assert len(err)==70 and max(err)<1e-12
    return dict(paired_predictions=n,groups=len(err),max_error=float(max(err)))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--measured',action='store_true',help='requires archived measured waves')
    p.add_argument('--save',action='store_true',help='write receipt when original waves were tested')
    opt=p.parse_args()
    data=evidence()
    if opt.measured:data['iop']=measured()
    txt=json.dumps(data,indent=2)
    print(txt)
    if opt.save and opt.measured:(OUT/'audit.json').write_text(txt+'\n')
