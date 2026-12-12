"""Diagnostic of background-centred global mixing, spectral bias and paired wins."""
import numpy as np
from time import perf_counter,process_time
from score_b import RUN,OUT,FIELDS,CASES,METHODS,write,read,BASE
from region_information import components

def span12(z,reference,case,m):
    # Columns are maps, rows are spatial locations. Retain the exact physical span by
    # constructing it directly in the model's native coordinates, never by noisy SVD.
    if m=='cone_JTV':native=z['weights']
    elif m=='multi_JTV':native=np.stack((z['theta'][0]-BASE,*z['strengths'],z['theta'][2]))
    elif m.startswith('debye'):
        native=z['theta'].copy();native[0]-=BASE
    else:
        spectra=z['eps'][:1 if m=='const' else 6]-BASE
        native=np.concatenate((spectra.real,spectra.imag))
    A=native.reshape(len(native),-1).T
    A=A/np.linalg.norm(A,axis=0)
    q,v=np.linalg.qr(A,mode='reduced')
    assert np.linalg.cond(v)<1.e7
    true=reference.reshape(3,-1).T.copy()
    true[:,0]-=BASE
    actual_norm=np.linalg.norm(true,axis=0)
    t=true/actual_norm
    # Every linearly recombined Debye map belongs to this column space.
    resid=t-q@(q.T@t)
    ratio=np.linalg.norm(resid,axis=0)
    np.testing.assert_allclose(resid,t-A@np.linalg.lstsq(A,t,rcond=None)[0],atol=1.e-10)
    x=(z['eps'][:6]-BASE).reshape(6,-1).T
    X=np.c_[x.real,x.imag]
    u,s,_=np.linalg.svd(X,full_matrices=False)
    h=u[:,s>1.e-10*s[0]]
    assert h.shape==q.shape
    np.testing.assert_allclose(resid,t-h@(h.T@t),atol=1.e-10)
    out=[]
    for j,f in enumerate(FIELDS):
        result=dict(case=case,method=m,field=f,columns=len(native),cond=np.linalg.cond(v),
            best_rel16=ratio[j],above_30=int(ratio[j]>=.3),orthogonality=np.linalg.norm(q.T@resid[:,j]))
        if 'theta' in z:
            p=z['theta'][j].ravel()-(BASE if j==0 else 0)
            error=(true[:,j]-p)/actual_norm[j]
            result['measured_rel16']=np.linalg.norm(error)
            result['rescalable']=np.linalg.norm(q.T@error)
            result['outside_fraction']=ratio[j]**2/np.dot(error,error)
            np.testing.assert_allclose(result['measured_rel16']**2,ratio[j]**2+result['rescalable']**2,atol=1.e-11)
        out.append(result)
    return out

def centroid(v,z,case):
    _,values,maps=components(v,case)
    a=v['theta16'][1]
    first=np.einsum('a,axyz->xyz',values[:,1]*values[:,2],maps)
    assert np.allclose(a,np.einsum('a,axyz->xyz',values[:,1],maps))
    times=np.divide(first,a,out=np.zeros_like(a),where=a>0)
    fit=z['tau_ps'];step=z['theta'][1]
    # Exclude exactly missing values, report both their weights and a continuous measure.
    ok=(a>0)&(step>0)
    weight=a*ok
    return dict(case=case,ref_ps=first.sum()/a.sum(),
        fit_ps=(fit*step).sum()/step.sum(),flat_13_rms_ps=np.sqrt(np.sum(a*(times-13.)**2)/a.sum()),
        covered_strength=weight.sum()/a.sum(),rms_ps=np.sqrt(np.sum(weight*(times-fit)**2)/weight.sum()),
        first_moment_rel=np.linalg.norm(first-step*fit)/np.linalg.norm(first),
        fraction_at_8=np.sum(step*(fit<=8.000001))/np.sum(step),
        fraction_at_20=np.sum(step*(fit>=19.999999))/np.sum(step))

def compare():
    # Count wins under successively stronger holdouts, retaining native spectra.
    def tab(k):return read(OUT/(k+'.csv'))
    controls={x['case']:float(x['h2_sigma']) for x in tab('b_flat')}
    s={(x['case'],x['method']):x for x in tab('b_scores')+tab('cone_scores')}
    p={(x['case'],x['method'],x['model'],x['field']):float(x['rel16']) for x in tab('b_parameters')+tab('cone_parameters')}
    rows=[]
    for method in METHODS[2:]+('cone_JTV',):
        for c in CASES:
            def value(m,k):return float(s[c,m][k])
            kind={'multi_JTV':'two','cone_JTV':'cone'}.get(method,'fixed')
            r=dict(case=c,method=method)
            for k in ('h1_sigma','h2_sigma','h12_sigma','h1_clean_sigma','h2_clean_sigma','h12_clean_sigma','mat16','mat32','mat16_h2','mat32_h2','interior','special','background_rms'):
                ours=value(method,k)
                opp=min(value(b,k) for b in METHODS[:2])
                r[k+'_ratio']=ours/opp
                r[k+'_win']=int(ours<opp)
            r['flat_win']=int(value(method,'h2_sigma')<controls[c])
            r['double']=int(r['h1_sigma_win'] and r['h2_sigma_win'])
            r['double_clean']=int(r['h1_clean_sigma_win'] and r['h2_clean_sigma_win'])
            r['triple']=r['double']*r['h12_sigma_win']
            r['base_model']=kind
            for alt in ('fixed','two','cone','best'):
                models=(alt,) if alt!='best' else ('fixed','two','cone')
                v=[p[c,method,kind,f]<min(p[c,b,q,f] for b in METHODS[:2] for q in models) for f in FIELDS]
                r['three_'+alt]=int(all(v))
                r['joint_'+alt]=int(r['double'] and all(v))
            rows.append(r)
    write('b_alternatives.csv',rows)
    for m in METHODS[2:]+('cone_JTV',):
        print(m,{k:sum(r[k] for r in rows if r['method']==m) for k in ('double','flat_win','double_clean','triple','joint_fixed','joint_two','joint_cone','joint_best')})
def main():
    start,clock=perf_counter(),process_time()
    rows=[];relax=[]
    for c in CASES:
        with np.load(RUN/'vault'/f'{c}.npz') as h:v=dict(h)
        for m in METHODS+('cone_JTV',):
            base=RUN/'cone' if m=='cone_JTV' else RUN
            with np.load(base/'predictions'/f'{c}_{m}.npz') as h:z=dict(h)
            rows.extend(span12(z,v['theta16'],c,m))
            if m=='multi_JTV':relax.append(centroid(v,z,c))
    write('b_span.csv',rows);write('b_relaxation.csv',relax)
    compare()
    write('b_span_cost.csv',[dict(wall_s=perf_counter()-start,cpu_s=process_time()-clock)])
if __name__=='__main__':main()
