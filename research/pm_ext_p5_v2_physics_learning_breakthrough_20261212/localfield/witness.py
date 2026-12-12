"""Seal and then score the independent, prediction-only single-cell alternative."""
from evaluate import *
from scipy.ndimage import binary_erosion
def audit_paths():
    _,batch=verify()
    for ids,f in batch:
        if ids['group'] in ('old','seam') and ids['arm']=='A':
            yield ids,f,Y/'audits'/f.name
def seal_witness():
    cases=list(audit_paths())
    assert len(cases)==24
    items=[]
    for ids,f,p in cases:
        q=read(p.with_suffix('.json'))
        sig=float(read(f.with_suffix('.json'))['sigma'])
        assert q['case']==p.stem and q['sigma']==sig
        tag='u'+str(read(E6/'lock.json')['step'])
        with np.load(p) as a,np.load(f) as main:
            assert np.array_equal(a['baseline'],main[tag+'_material'])
            x=a['baseline'].ravel()
            mask=binary_erosion((x>=.30).reshape(24,24,24)).ravel()&(x>=.6)
            assert q['eligible']==bool(mask.any())
            if q['eligible']:
                i=q['position']
                assert i==int(np.argmax(np.where(mask,x,-1.)))
                assert len(q['trials'])==3 and q['pde']<=1.e-5
                initial=a['history'][0].ravel()
                assert initial[i]==0. and np.array_equal(np.delete(x,i),np.delete(initial,i))
                path=a['history'].reshape(4,-1)
                assert not np.any(path[:,i]) and np.all((path>=0.)&(path<=5.5))
                assert (abs(path-initial).max()<=.300000000001)
                assert (path[:,x<.3]==x[x<.3]).all()
                D=[q['initial_D']]+[k['D'] for k in q['trials']]
                assert np.all(np.diff(D)<=1.e-10)
                assert q['charged_s']<=q['verified_s']<=q['total_s']
                for key in ('single','hole'):
                    for k,shape in [('fit',(4,24,4,4)),('h1',(4,24,2,4)),('h2',(24,4,4))]:
                        val=a[key+'_'+k];assert val.shape==shape and np.isfinite(val).all()
                dist=np.linalg.norm(take_upper(a['single_fit']-a['hole_fit']))/sig
                assert abs(dist-q['distance'])<=1.e-6 and abs(D[-1]-dist)<=1.e-6
        items.append(str(p.relative_to(Y)))
    state=dict(complete=True,count=len(items),files=items,closed=now())
    p=E6/'witness_seal.json'
    if p.exists():assert dict(read(p),closed=state['closed'])==state
    else:write_json(p,state)
    print('locked',state['count'],'single-cell tests')
def confirm():
    mark=read(E6/'witness_seal.json')
    assert mark['complete'] and mark['count']==24
    assert [str(p.relative_to(Y)) for _,_,p in audit_paths()]==mark['files']
def score_probe():
    confirm()
    from scipy.special import log_ndtr
    rows=[]
    for ids,f,p in audit_paths():
        meta=read(p.with_suffix('.json'));sig=meta['sigma']
        out=dict(**ids,**{k:v for k,v in meta.items() if not isinstance(v,(list,dict))})
        rows.append(out)
        if not meta['eligible']:continue
        wave,s=raw(ids)
        assert sig==s
        def noise(z,key):
            v=take_upper(z) if key!='h1' else z.ravel()
            return np.asarray(v).ravel()
        with np.load(p) as a,np.load(truthfile(ids['group'],ids['target'])) as z:
            pos=meta['position']
            x=a['baseline'];u=a['history'][-1]
            t=z['x_fine']
            out.update(removed=float(x.ravel()[pos]),actual=float(t.ravel()[pos]),site=str(tuple(map(int,np.unravel_index(pos,t.shape)))),
                 initial_l2=rel(x,t),other_l2=rel(u,t),inside_roi=int(z['roi_mask'].ravel()[pos]) if ids['group']=='seam' else None)
            for key in ['fit','h1','h2']:
                y=wave if key=='fit' else z[key+'_'+str(ids['snr'])]
                sig0=s if key=='fit' else float(z[f"{key}_sigma_{ids['snr']}"])
                diff=noise(a['hole_'+key]-a['single_'+key],key)/sig0
                base=noise(a['single_'+key]-y,key)/sig0
                other=base+diff
                length=np.sqrt(2*diff.size)
                out[key+'_D']=float(np.linalg.norm(diff))
                out[key+'_llr']=float(-np.vdot(diff,base).real-.5*np.vdot(diff,diff).real)
                out[key+'_base_sigma']=float(np.linalg.norm(base)/length)
                out[key+'_hole_sigma']=float(np.linalg.norm(other)/length)
            D=np.linalg.norm([out[k+'_D'] for k in ('fit','h1','h2')])
            out['all_D']=D;out['log10_pe_3']=float(log_ndtr(-D/2)/np.log(10))
            out['pair_under_wave_limits']=int(all(out[key+'_'+which+'_sigma']<=cut for key,cut in [('h1',9),('h2',12)] for which in ('base','hole')))
    write_csv(E6/'witness.csv',rows)
    print('qualifying',sum(q['eligible'] for q in rows),'strong',sum(q.get('warning',False) for q in rows))
if __name__=='__main__':
    assert sys.argv[1] in ('seal','score')
    (seal_witness if sys.argv[1]=='seal' else score_probe)()
