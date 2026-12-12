"""Post-seal interpretation. Signed changes use the same endpoint pair as the headline scores."""
from grade import *
from readback import vectors

def run():
    meta,p,m=sealed()
    assert read_json(BASE/'verification.json')['count']==len(meta['rows'])
    start=clock()
    arms=meta['arms']
    ref=protected()
    tangent=read_npz(OUTPUT/'tangent.npz')
    assert list(tangent['parts'])==['axial','mixed','remainder']
    dbl=read_npz(OUTPUT/'double.npz')
    legal=np.stack([r[0] for r in vectors()])
    scale=np.sqrt(2.)*HOLDOUT_SIGMA
    sfit=np.sqrt(2.)*contract()['conditions'][KEY]['thermal_sigma']
    sigma=dict(fit=sfit,h1=scale,h2=scale)
    noisy=dict(fit=upper(legal).reshape(ND,-1),h1=ref['h1_raw'].reshape(ND,-1),h2=upper(ref['h2_raw']).reshape(ND,-1))
    forecasts=dict(fit=upper(m['fit']).reshape(ND,len(arms),-1),h1=p['h1'].reshape(ND,len(arms),-1),
                   h2=upper(p['h2']).reshape(ND,len(arms),-1))
    paired=csv_rows('deltas.csv')
    out=[];energy=[]
    for d in paired:
        tag=d['contrast'];a,b=tag.split('-')
        o=d['object_id']
        i,j,k=OBJECTS.index(o),arms.index(a),arms.index(b)
        x1,x0=p['x'][i,j].ravel(),p['x'][i,k].ravel()
        u1,u0=p['u'][i,j].ravel(),p['u'][i,k].ravel()
        q1=u1-full(x1);q0=u0-full(x0)
        truth=ref['truth_fine'][i].ravel()
        true6=ref['truth'][i].ravel()
        t=avg(truth)
        q=truth-full(t)
        mean_delta=8.*(x1-x0)@(x1+x0-2.*t)/np.linalg.norm(truth)**2
        detail_delta=(q1-q0)@(q1+q0-2.*q)/np.linalg.norm(truth)**2
        coarse_delta=(x1-x0)@(x1+x0-2.*true6)/np.linalg.norm(true6)**2
        whole=(u1-u0)@(u1+u0-2.*truth)/np.linalg.norm(truth)**2
        assert abs(whole-mean_delta-detail_delta)<1e-9
        S=np.array(list(itertools.product([-1.,1.],repeat=3)))
        axis=lambda v:((v.ravel()[GROUP]@S/8.)@S.T).ravel()[REV]
        v1,v0,t1=axis(q1),axis(q0),axis(q)
        w1,w0,t0=q1-v1,q0-v0,q-t1
        axial=(v1-v0)@(v1+v0-2.*t1)/np.linalg.norm(truth)**2
        mixed=(w1-w0)@(w1+w0-2.*t0)/np.linalg.norm(truth)**2
        assert abs(axial+mixed-detail_delta)<1.e-10
        energy.append(dict(axial_delta=axial,mixed_delta=mixed,object_id=o,panel=('replay' if i<6 else 'new'),contrast=tag,mean_delta=mean_delta,detail_delta=detail_delta,
                    total_delta=whole,coarse_delta=coarse_delta,mean_move=np.linalg.norm(x1-x0),
                    detail_move=np.linalg.norm(q1-q0),error=whole-mean_delta-detail_delta))
        for group in ('fit','h1','h2'):
            weight=sigma[group]
            x=forecasts[group][i,j]/weight
            z=forecasts[group][i,k]/weight
            target=noisy[group][i]/weight
            actual=float(rms(x-target)-rms(z-target))
            if group!='fit':assert abs(actual-float(d[group]))<1e-9
            alt1=dbl[group][i,j]/weight
            alt0=dbl[group][i,k]/weight
            alternate=float(rms(alt1-target)-rms(alt0-target))
            bound=float(rms(alt1-x)+rms(alt0-z))
            assert abs(actual-alternate)<=bound+1e-11
            parts=(tangent[group][i,j]-tangent[group][i,k])/weight
            residual=x+z-2.*target
            denom=rms(x-target)+rms(z-target)
            contributions=[inner(v,residual)/denom for v in parts]
            assert abs(actual-sum(contributions))<1e-9
            magnitudes=[float(rms(v)) for v in parts]
            cosine=inner(parts[0],parts[1])/max(magnitudes[0]*magnitudes[1],1.e-30) if magnitudes[0]>1e-10 else None
            out.append(dict(object_id=o,panel=('replay' if i<6 else 'new'),contrast=tag,group=group,delta=actual,
                axial=contributions[0],mixed=contributions[1],remainder=contributions[2],
                closure=actual-sum(contributions),prediction_move=float(rms(x-z)),axial_norm=magnitudes[0],
                mixed_norm=magnitudes[1],remainder_norm=magnitudes[2],cosine=cosine,
                double_delta=alternate,bound=bound,separation=abs(actual)/max(bound,1.e-30),
                same_sign=np.sign(actual)==np.sign(alternate)))
    save_csv(BASE/'components.csv',out)
    save_csv(BASE/'material_split.csv',energy)
    precision=read_json(BASE/'precision.json')
    stats=dict(max_closure=max(abs(r['closure']) for r in out),
               max_material_closure=max(abs(r['error']) for r in energy),double=precision)
    relevant=[r for r in out if r['group']!='fit' and r['prediction_move']>0.]
    stats['identical_waves']=sum(1 for r in out if r['group']!='fit' and r['prediction_move']==0.)
    stats['waves']=len(relevant)
    stats['same_sign']=sum(int(r['same_sign']) for r in relevant)
    stats['separation']={tag:min(r['separation'] for r in relevant if r['contrast']==tag)
              for tag in sorted(set(r['contrast'] for r in relevant))}
    stats['elapsed_s']=clock()-start
    write_json(BASE/'post_seal.json',as_json(stats))
    print('Post-seal precision',stats['same_sign'],stats['waves'],stats['max_closure'])
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
