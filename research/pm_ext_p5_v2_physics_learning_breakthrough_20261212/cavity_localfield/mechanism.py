"""Post-seal audit of the coordinate map and of guide transfer to accepted material."""
from grade import *
from scipy.special import expit
from statistics import median
def norm(v):return float(np.linalg.norm(v))
def cosine(v,w):
    return float(v@w/max(norm(v)*norm(w),1.e-30))
def sphere(chi):return 3.-9./(3.+chi)
def inv(p):return 9./(3.-p)-3.
def field(x,xyz):
    """Independent float64 evaluation from saved weights. No optimizer or target."""
    parts=[2*xyz]
    for q in (.5,1.,1.98,2.52):
        phase=2.*np.pi*q*xyz
        parts.extend([np.cos(phase)/np.sqrt(max(1.,q)),np.sin(phase)/np.sqrt(max(1.,q))])
    h=np.concatenate(parts,1)
    shapes=[(27,48),(48,),(48,48),(48,),(48,1),(1,)]
    sizes=[np.prod(z) for z in shapes]
    assert sum(sizes)==x['field_weights'].size==3745
    W1,b1,W2,b2,W3,b3=[v.reshape(z) for v,z in zip(np.split(x['field_weights'].astype(float),np.cumsum(sizes)[:-1]),shapes)]
    v=h@W1+b1
    g=v*expit(v)
    z=g@W2+b2
    return ((g+z*expit(z))@W3+b3).ravel()*float(x['field_scale'])

def run():
    tick=clock();receipt,p,m=sealed()
    assert read_json(BASE/'verification.json')['count']==48
    truth=protected()
    db=read_npz(OUTPUT/'double.npz')
    traj={(r['object_id'],r['arm']):r for r in csv_rows('scores.csv')}
    a=(np.arange(12)+.5)/12.-.5
    xyz=np.stack(np.meshgrid(a,a,a,indexing='ij'),-1).reshape(-1,3)
    w=np.maximum(0.,1.-abs(np.clip((a+.5)*6.-.5,0.,5.)[:,None]-np.arange(6)[None,:]))
    def interpolate(v):return np.einsum('ai,bj,ck,ijk->abc',w,w,w,v.reshape(6,6,6),optimize=True).ravel()
    records=[];pairs=[];coords=[]
    for i,obj in enumerate(OBJECTS):
        y=truth['truth_fine'][i].ravel()
        true_mean=avg(y)
        dstar=y-full(true_mean)
        denominator=norm(dstar)**2
        m0=p['x'][i,0].ravel()
        chi=full(m0)
        assert denominator>0.
        jensen=sphere(true_mean)-avg(sphere(y))
        identity=9.*avg(dstar*dstar/(3.+y))/(3.+true_mean)**2
        assert np.min(jensen)>=-1.e-12 and np.max(abs(jensen-identity))<1.e-12
        h=1.e-5
        deriv=(inv(sphere(m0)+h)-inv(sphere(m0)-h))/(2.*h)
        ratio=(1.+m0/3.)**4
        fd_gap=norm(deriv**2-ratio)/norm(ratio)
        assert fd_gap<1.e-8
        linear=interpolate(m0)
        harmonic=1./interpolate(1./(m0+3.))-3.
        assert min(linear-harmonic)>=-1.e-12
        coords.append(dict(object_id=obj,panel=group(i),true_jensen_rms=rms(jensen),
           true_jensen_max=max(jensen),jensen_identity=max(abs(jensen-identity)),
           harmonic_gap_rms=rms(linear-harmonic),harmonic_gap_max=max(linear-harmonic),
           actual_mean_max=max(m0),p_max=max(sphere(m0)),max_curvature_ratio=max(ratio),
           directional_gap=fd_gap,diag_chain=norm(db['chi_diag'][i]*ratio-db['polar_diag'][i])/norm(db['polar_diag'][i])))
        detail={};guide={};raws={}
        for j,arm in enumerate(receipt['arms']):
            objfile=read_npz(OUTPUT/f'{obj}_{arm}.npz')
            raw=objfile['raw_guide'];g=objfile['guide']
            chi_err=norm(objfile['chi_diag']-db['chi_diag'][i])/norm(db['chi_diag'][i])
            assert chi_err<1.e-7
            field_error=curvature_err=0.
            mode='polar' if arm in ('B','L') else 'chi'
            if arm!='C0':
                reference=db[mode+'_diag'][i]
                curvature_err=norm(objfile['fit_diag']-reference)/norm(reference)
                assert curvature_err<1.e-7
                if arm=='L':
                    field_error=norm(harmonic-raw)/max(norm(raw),1.e-16)
                    assert field_error<1.e-12
                else:
                    ref=np.clip(field(objfile,xyz),0.,12./7. if arm=='B' else 4.)
                    actual=objfile['sample_coordinate']
                    field_error=norm(ref-actual)/max(norm(actual),1.e-16)
                    assert field_error<1.e-4
            u=p['u'][i,j].ravel()
            assert np.array_equal(u,objfile['u'])
            v=g-chi
            d=u-chi
            detail[arm]=d;guide[arm]=v;raws[arm]=raw
            prior_gain=(2.*v@dstar-v@v)/denominator
            actual_gain=(2.*d@dstar-d@d)/denominator
            assert abs(actual_gain-float(traj[obj,arm]['resolved_fraction']))<1.e-9
            records.append(dict(object_id=obj,panel=group(i),arm=arm,mode=mode,
                original_diag_err=chi_err,fit_diag_err=curvature_err,field_relative=field_error,
                raw_mean_bias=rms(avg(raw)-m0),projection_shift=rms(g-raw),
                guide_rms=rms(v),detail_rms=rms(d),guide_truth_cos=cosine(v,dstar),
                detail_truth_cos=cosine(d,dstar),guide_output_cos=cosine(v,d),
                guide_gain=prior_gain,output_gain=actual_gain,physics_gain=actual_gain-prior_gain,
                guide_error=rms(v-dstar),output_error=rms(d-dstar)))
        for tag in receipt['lock']['comparisons']:
            f,b=tag.split('-')
            dr=raws[f]-raws[b];dv=guide[f]-guide[b];dd=detail[f]-detail[b]
            if norm(dr)>1.e-12:assert norm(dv)<=norm(dr)+1.e-9
            transfer=cosine(dv,dd)
            d=detail[b]
            v=guide[b]
            vals=dict(object_id=obj,panel=group(i),contrast=tag,raw_distance=norm(dr),
                 guide_distance=norm(dv),output_distance=norm(dd),
                 projection_ratio=norm(dv)/max(norm(dr),1.e-30),
                 transfer_ratio=norm(dd)/max(norm(dv),1.e-30),transfer_cos=transfer,
                 guide_gain=(2.*dv@(dstar-v)-dv@dv)/denominator,
                 useful_term=2.*dd@(dstar-d)/denominator,energy_cost=(dd@dd)/denominator,
                 output_gain=(2.*dd@(dstar-d)-dd@dd)/denominator)
            assert abs(vals['output_gain']-float(traj[obj,f]['resolved_fraction'])+float(traj[obj,b]['resolved_fraction']))<1e-9
            pairs.append(vals)
    save_csv(BASE/'coordinate.csv',coords)
    save_csv(BASE/'mechanism.csv',records)
    save_csv(BASE/'paired_effects.csv',pairs)
    summary=dict(elapsed_s=clock()-tick,maximums={k:max(r[k] for r in records) for k in
                 ('original_diag_err','fit_diag_err','field_relative')},
                 identities={k:max(r[k] for r in coords) for k in ('directional_gap','diag_chain','jensen_identity')})
    for panel in ('replay','new'):
        block={}
        for data,key,skip in [(coords,None,2),(records,'arm',4),(pairs,'contrast',3)]:
            tags=sorted({r[key] for r in data}) if key else ['group']
            for a0 in tags:
                sample=[r for r in data if r['panel']==panel and (not key or r[key]==a0)]
                assert len(sample)==6
                block[a0]={k:float(median(r[k] for r in sample)) for k in list(sample[0])[skip:]}
        summary[panel]=block
    write_json(BASE/'mechanism.json',as_json(summary))
    print('Checked coordinates and physical transfer',summary['maximums'],summary['identities'])
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
