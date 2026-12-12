"""Post-seal checks of Walsh subspaces, Gram energy, box losses and accepted estimates."""
from grade import *
from scipy.special import expit
def norm(v):return float(np.linalg.norm(v))
def cosine(v,w):
    return float(v@w/max(norm(v)*norm(w),1.e-30))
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

def basis():
    signs=np.array(list(itertools.product([-1.,1.],repeat=3)))
    a,b,c=signs.T
    W=np.column_stack((np.ones(8),a,b,c,a*b,a*c,b*c,a*b*c))
    return W/np.sqrt(8.)

def visibility(x,G,dom):
    W=basis()
    gram=W.T@G@W
    diag=np.diagonal(gram,axis1=1,axis2=2)
    assert np.allclose(diag.sum(1),np.trace(G,axis1=1,axis2=2),rtol=1e-10)
    tr=diag.sum(0)
    value=diag[dom].sum(0)
    a=value[1:4].sum();b=value[4:].sum()
    local=diag[:,1:4].sum(1)
    total=diag[:,1:].sum(1)
    z=np.divide(local,total,out=np.zeros_like(total),where=total>0.)
    return dict(blocks=int(dom.sum()),upper=value[0],first=a,mixed=b,main=float(a/(a+b)) if a+b>0. else 0.,
               first_per_column=a/(3.*dom.sum()),other_per_column=b/(4.*dom.sum()),
               per_axis_ratio=(4./3.)*a/max(b,1.e-30),
               median=float(np.median(z[dom])),pass_blocks=int(np.sum(z[dom]>.5)),passed=bool(a>b),
               cross_norm=float(norm(gram[dom,1:4,4:]))),diag,z

def restore_axis(target,mean):
    """Independent bisection for projected truth or guidance. No online fit."""
    W=basis()[:,1:4]*np.sqrt(8.)
    a=target[GROUP]@W/8.
    scale=np.minimum(mean,4.-mean)
    lo=np.zeros_like(mean)
    hi=abs(a).max(1)
    for _ in range(56):
        x=(lo+hi)*.5
        mask=np.maximum(abs(a)-x[:,None],0.).sum(1)>scale
        lo=np.where(mask,x,lo);hi=np.where(mask,hi,x)
    q=np.sign(a)*np.maximum(abs(a)-hi[:,None],0.)
    return (mean[:,None]+q@W.T).ravel()[REV],int(np.sum(abs(a).sum(1)>scale+1.e-10))

def run():
    receipt,p,m=sealed();arms=receipt['arms']
    assert read_json(BASE/'verification.json')['count']==48
    truth=protected()
    db=read_npz(OUTPUT/'double.npz')
    G=read_npz(OUTPUT/'block_gram.npz')
    assert list(G['ids'])==OBJECTS and np.array_equal(G['idx'],GROUP)
    assert G['arm'].item()=='C0' and abs(G['sigma_real'][0]-sigma())<1.e-14
    markers=[];rigid=[];cells=[];estimates=[];paths=[];matched=[];qstats=[]
    W=basis()
    for i,obj in enumerate(OBJECTS):
        m0=p['x'][i,0].ravel()
        u0=full(m0);inside=(m0>0.)&(m0<4.)
        t=truth['truth_fine'][i].ravel()
        d=t-full(avg(t));norm2=float(t@t)
        coef=t[GROUP]@W
        d1=coef[:,1:4];d2=coef[:,4:]
        details=float(d@d)
        assert abs(details-norm(d1)**2-norm(d2)**2)<1.e-8
        fixed=norm(full(m0-avg(t)))**2
        ti,clip=restore_axis(t,m0)
        unrestricted=project(t[GROUP],m0).ravel()[REV]
        ideal1=norm(t-ti)**2
        ideal7=norm(t-unrestricted)**2
        boxloss=norm(d1-(ti[GROUP]@W)[:,1:4])**2
        assert abs(ideal1-fixed-norm(d2)**2-boxloss)<1.e-8
        assert ideal7<=ideal1+1.e-8
        rigid.append(dict(object_id=obj,panel=group(i),active=int(inside.sum()),clipped=clip,
                     c0_rel=norm(u0-t)/norm(t),best_full=np.sqrt(ideal7/norm2),
                     best_three=np.sqrt(ideal1/norm2),gap=(np.sqrt(ideal1)-np.sqrt(ideal7))/norm(t),
                     mean_sq=fixed/norm2,mixed_sq=norm(d2)**2/norm2,box_sq=boxloss/norm2,
                     truth_share=norm(d1)**2/details,active_share=norm(d1[inside])**2/norm(coef[inside,1:])**2,
                     maximum_recovery=1.-(ideal1-fixed)/details,
                     mixed_truth_outside=norm(d2[~inside])**2/details))
        for field_name in ('fit','h1','h2'):
            gram=G[field_name][i]
            assert np.max(abs(gram-gram.transpose(0,2,1)))<1e-8
            for lab,dom in [('active',inside),('all',np.ones(216,dtype=bool))]:
                q,diag,rho=visibility(m0,gram,dom)
                markers.append(dict(object_id=obj,panel=group(i),band=field_name,subset=lab,**q))
            if field_name=='fit':
                assert np.allclose(8.*diag[:,0],db['chi_diag'][i],rtol=1.e-10,atol=1.e-9)
            for c0 in range(216):
                cells.append(dict(object_id=obj,panel=group(i),band=field_name,block=c0,
                     active=int(inside[c0]),mean=m0[c0],rho=rho[c0],**dict(zip(('dc','x','y','z','xy','xz','yz','xyz'),diag[c0]))))
        byarm={}
        for j,arm in enumerate(arms):
            x=read_npz(OUTPUT/f'{obj}_{arm}.npz')
            trace,qps,record,info=json.loads(str(x['trace_json']))
            ctx=dict(object_id=obj,panel=group(i),arm=arm)
            err=0.
            if arm in ('B','N'):
                raw=np.clip(field(x,XYZ.reshape(-1,3)),0.,4.)
                err=float(abs(raw-x['raw_guide']).max())
                assert err<5.e-5
            rel_curv=norm(x['chi_diag']-db['chi_diag'][i])/norm(db['chi_diag'][i])
            assert rel_curv<1.e-5
            h=x['guide']
            h1=(h[GROUP]@W)[:,1:4]
            h2=(h[GROUP]@W)[:,4:]
            projected,clipped=restore_axis(h,m0)
            final=x['u']
            y1=(final[GROUP]@W)[:,1:4]
            y2=(final[GROUP]@W)[:,4:]
            gain_axis=1.-norm(y1-d1)**2/norm(d1)**2
            gain_mixed=1.-norm(y2-d2)**2/norm(d2)**2
            improvement=(norm(d1)**2*gain_axis+norm(d2)**2*gain_mixed)/details
            assert abs(improvement-(1.-(norm(t-final)**2-fixed)/details))<1.e-9
            if arm in ('B','D'):
                assert abs(y2).max()<1.e-10 and norm(t-final)**2>=ideal1-1.e-9
            estimates.append(dict(**ctx,field_max=err,curvature_rel=rel_curv,axis_gain=gain_axis,mixed_gain=gain_mixed,
               detail_gain=improvement,guide_axis_norm=norm(h1),guide_mixed_norm=norm(h2),
               recovered_axis_norm=norm(y1),recovered_mixed_norm=norm(y2),
               guide_gain=1.-norm(h-u0-d)**2/details,projected_gain=1.-norm(projected-u0-d)**2/details,
               clipped_guide=clipped,unconstrained_axis_frac=norm(h1)**2/max(norm(h1)**2+norm(h2)**2,1.e-30),
               axis_distance_from_best=norm(y1-(ti[GROUP]@W)[:,1:4])))
            for entry in qps:
                if entry['stage']!='details':continue
                v=x['candidates'][entry['iteration']]
                qstats.append(dict(**ctx,step=entry['iteration']+1,kkt=entry['kkt'],newton=entry['newton'],
                   boundary=entry.get('boundary'),dipole=int(entry['dipole']),mixed_norm=norm((v[GROUP]@W)[:,4:]),
                   active=int(inside.sum()),least_child=v.min(),greatest_child=v.max()))
            seq=[(z,v) for z,v in zip([z for z in trace if z['n']==12],x['probes12']) if z['accepted']]
            accepted=[z for z in seq if z[0]['stage']!='details'][-1:]+[z for z in seq if z[0]['stage']=='details']
            byarm[arm]=[]
            for step,(z,v) in enumerate(accepted):
                values=dict(**ctx,step=step,raw_sse=z['sse'],charged_prefix=z['charged_s'],
                    fine_l2=norm(v-t)/norm(t),fine_iou=np.sum((v>=.35)&(t>=.35))/np.sum((v>=.35)|(t>=.35)),
                    mean_max=abs(avg(v)-m0).max())
                paths.append(values);byarm[arm].append(values)
        for tag in receipt['lock']['comparisons']:
            l,r=tag.split('-');pl,pr=byarm[l],byarm[r]
            k=min(len(pl),len(pr))-1
            v=dict(object_id=obj,panel=group(i),contrast=tag,common=k,left=len(pl)-1,right=len(pr)-1)
            for key in ['fine_l2','fine_iou','raw_sse']:
                dif=pl[-1][key]-pr[-1][key];prefix=pl[k][key]-pr[k][key]
                v.update({key+'_prefix':prefix,key+'_suffix':dif-prefix,key+'_total':dif})
            matched.append(v)
    for label,rows in [('visibility',markers),('visibility_blocks',cells),('oracle',rigid),('mechanism',estimates),
                      ('path_materials',paths),('matched_steps',matched),('moment_steps',qstats)]:
        save_csv(BASE/(label+'.csv'),rows)
    report=dict(objects=ND,rows=len(estimates),max_field=max(s['field_max'] for s in estimates),
            max_curvature=max(s['curvature_rel'] for s in estimates),details=len(qstats),paths=len(paths),
            max_mixed=max(v['mixed_norm'] for v in qstats if v['dipole']))
    for panel in ('replay','new'):
        report[panel]={}
        for band in ('fit','h1','h2'):
            z=[v for v in markers if v['panel']==panel and v['band']==band and v['subset']=='active']
            x=np.array([v['main'] for v in z])
            report[panel][band]=dict(majority=int(np.sum(x>.5)),median=float(np.median(x)),smallest=float(x.min()),largest=float(x.max()))
    write_json(BASE/'mechanism.json',as_json(report));print(report)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
