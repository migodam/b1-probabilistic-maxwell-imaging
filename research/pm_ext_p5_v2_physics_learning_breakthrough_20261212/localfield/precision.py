"""Post-seal reread of fresh double-precision wave predictions, never used to choose materials."""
from witness import *
from scipy.special import ndtr
def main():
    confirm()
    base=records('witness')
    out=[]; diagnostics=[]
    for ids,f,p in audit_paths():
        meta=read(p.with_suffix('.json'))
        r=unique(base,case=p.stem)
        path=Y/'precision'/p.name
        summary=read(path.with_suffix('.json'))
        assert len(summary['rows'])==10
        row=dict(**ids,device=summary['device'],seconds=summary['elapsed'])
        for side in ['a','b']:
            states=[s for s in summary['rows'] if s['side']==side]
            assert [s['freq'] for s in states]==list(FREQUENCIES)
            for s in states:
                assert len(s['per_rhs_original_residuals'])==(18 if s['freq']!=FREQUENCIES[-1] else 16)
                assert max(s['per_rhs_original_residuals'])==s['max_original_residual']<=1.e-9
                diagnostics.append(dict(**ids,**{k:v for k,v in s.items() if not isinstance(v,list)}))
        row['max_error']=max(s['max_original_residual'] for s in summary['rows'])
        row['max_asymmetry']=max(s['impedance_reciprocity'] for s in summary['rows'])
        yfit,sfit=raw(ids)
        assert sfit==meta['sigma']
        with np.load(path) as a,np.load(p) as archive,np.load(truthfile(ids['group'],ids['target'])) as z:
            for key,n in [('fit',960),('h1',768),('h2',240)]:
                sig=meta['sigma'] if key=='fit' else float(z[key+'_sigma_'+str(ids['snr'])])
                def stack(u):
                    assert np.isfinite(u).all()
                    v=u.ravel() if key=='h1' else take_upper(u)
                    assert v.size==n
                    return v/sig
                d0=stack(archive['hole_'+key]-archive['single_'+key])
                d=stack(a['b_'+key]-a['a_'+key])
                row[key+'_D']=float(np.linalg.norm(d))
                row[key+'_first_D']=float(np.linalg.norm(d0))
                row[key+'_change']=float(np.linalg.norm(d-d0))
                assert abs(row[key+'_first_D']-float(r[key+'_D']))<=1.e-8
                y=yfit if key=='fit' else z[key+'_'+str(ids['snr'])]
                for label in ['a','b']:
                    row[label+'_'+key+'_sigma']=float(np.linalg.norm(stack(a[label+'_'+key]-y))/np.sqrt(2*n))
                base_residual=stack(a['a_'+key]-y)
                row[key+'_llr']=float(-np.vdot(d,base_residual).real-.5*np.vdot(d,d).real)
            row['held_llr']=row['h1_llr']+row['h2_llr']
            row['joint_llr']=row['held_llr']+row['fit_llr']
            row['increase_l2']=float(r['other_l2'])-float(r['initial_l2'])
            row['max_abs_change']=float(abs(archive['baseline']-archive['history'][-1]).max())
            row['support']=int(len(archive['active']))
            row['changed_001']=int((abs(archive['baseline'].ravel()-archive['history'][-1].ravel())[archive['active']]>=.01).sum())
            row['both_within']=int(all(row[a+'_'+key+'_sigma']<=th for a in ('a','b') for key,th in [('h1',9),('h2',12)]))
            row['both_before']=r['pair_under_wave_limits']
        for code,keys in [('fit',['fit']),('fit_h1',['fit','h1']),('fit_h2',['fit','h2']),('combined',['fit','h1','h2'])]:
            D=float(np.linalg.norm([row[k+'_D'] for k in keys]))
            row[code+'_D']=D
            row[code+'_pe']=float(ndtr(-D/2))
            row[code+'_alert']=int(D<=1.)
        out.append(row)
    assert len(out)==24 and len(diagnostics)==240
    write_csv(E6/'precision.csv',out)
    write_csv(E6/'precision_fields.csv',diagnostics)
    print(len(out),'max residual',max(r['max_error'] for r in out))
    for k in ['fit','fit_h1','fit_h2','combined']:
        print(k,'min',min(r[k+'_D'] for r in out),'max',max(r[k+'_D'] for r in out),'alerts',sum(r[k+'_alert'] for r in out))
    print('double seconds',sum(r['seconds'] for r in out),'pair both within',sum(r['both_within'] for r in out))
    print('most ambiguous',min(out,key=lambda r:r['combined_D']))
if __name__=='__main__':main()
