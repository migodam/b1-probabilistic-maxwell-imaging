"""Post-seal checks of trajectories, neural sampling, projected residual fractions and endpoints."""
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

def run():
    receipt,p,m=sealed()
    assert read_json(BASE/'verification.json')['count']==60
    truth=protected()
    db=read_npz(OUTPUT/'double.npz')
    orbit=[];samples=[];pairs=[];paths=[];matched=[];switched=[]
    arms=receipt['arms']
    for i,obj in enumerate(OBJECTS):
        ref=truth['truth_fine'][i].ravel()
        low=truth['truth'][i].ravel()
        true_mean=avg(ref);detail=ref-full(true_mean)
        u0=p['u'][i,0].ravel()
        m0=p['x'][i,0].ravel()
        path={}
        data={}
        for j,a in enumerate(arms):
            rec=read_npz(OUTPUT/f'{obj}_{a}.npz')
            trace,qps,info,ctrl=json.loads(str(rec['trace_json']))
            s=rec['u']
            h=rec['guide']
            guide_detail=h-u0
            est_detail=s-full(rec['x'])
            projection=norm(detail)**2
            db_rel=norm(rec['chi_diag']-db['chi_diag'][i])/norm(db['chi_diag'][i])
            assert db_rel<1.e-5
            err=0.
            if a in ('B','N','J'):
                y=np.clip(field(rec,XYZ.reshape(-1,3)),0.,4.)
                err=float(abs(y-rec['raw_guide']).max())
                assert err<5e-5
            for stage in qps:
                if stage['stage']!='details':continue
                k=stage['iteration']
                alpha=[t for t in trace if t['stage']=='details' and t['iteration']==k]
                success=[t for t in alpha if t['accepted']]
                ne=stage['history']
                q=dict(object_id=obj,panel=group(i),arm=a,step=k+1,history=ne,
                       corrected=int(stage['weight_used']),rank=stage['rank_used'],
                       df=stage['df_reduction'],sigma_max=stage['max_remainder_scale'],
                       raw=stage['raw_sse_at_step'],weighted=stage['weighted_sse_at_step'],
                       acceptance=int(bool(success)),attempts=len(alpha),
                       fraction_removed=1.-stage['weighted_sse_at_step']/stage['raw_sse_at_step'],
                       mean_direction=stage['mean_direction'],kkt=stage['kkt'])
                if success:
                    e=rec['innovations'][ne];q['remainder']=norm(e)
                    rat=norm(e)/max(norm(rec['secants'][ne]),1.e-30)
                    q['remainder_to_secant']=rat
                    assert success[0]['transition']==ne+1
                    q['next_remainder_fraction_removed']=0.
                    if ne>0:
                        E=rec['innovations'][:ne].T/np.sqrt(ne)
                        nxt=float((e@E)@np.linalg.solve(np.eye(ne)+E.T@E,E.T@e))
                        q['next_remainder_fraction_removed']=nxt/max(e@e,1.e-30)
                orbit.append(q)
            samples.append(dict(object_id=obj,panel=group(i),arm=a,chi_curvature_rel=db_rel,field_max=err,
                   fixed_blocks=np.sum((m0==0.)|(m0==4.)),active_blocks=np.sum((m0>0.)&(m0<4.)),
                   original_moves=ctrl['anchor_steps'],mean_move=norm(m0-rec['x']),
                   mean_flips=np.count_nonzero((m0>=.35)!=(rec['x']>=.35)),
                   fine_flips=np.count_nonzero((u0>=.35)!=(s>=.35)),
                   guide_overlap=cosine(guide_detail,detail),estimated_overlap=cosine(est_detail,detail),
                   guide_gain=1.-norm(guide_detail-detail)**2/projection,
                   detail_gain=1.-norm(est_detail-detail)**2/projection,
                   mean_gain=8.*(norm(m0-true_mean)**2-norm(rec['x']-true_mean)**2)/norm(ref)**2))
            for code in np.flatnonzero((m0>=.35)!=(rec['x']>=.35)):
                rx,ry,rz=np.unravel_index(code,(6,6,6))
                switched.append(dict(object_id=obj,panel=group(i),arm=a,x=rx,y=ry,z=rz,
                    initial=m0[code],final=rec['x'][code],reference=low[code],
                    present=int(low[code]>=.35),lost=int(rec['x'][code]<.35),
                    improved=int((rec['x'][code]>=.35)==(low[code]>=.35))))
            data[a]=rec
            seq=[z for z in trace if z['n']==12]
            legal=[(z,v) for z,v in zip(seq,rec['probes12']) if z['accepted']]
            path[a]=[u for u in legal if u[0]['stage']!='details'][-1:]+[u for u in legal if u[0]['stage']=='details']
            out=[]
            for step,(z,v) in enumerate(path[a]):
                mean=avg(v) if a not in ('C0','N') and step else m0
                r=dict(object_id=obj,panel=group(i),arm=a,step=step,raw_sse=z['sse'],charged_prefix=z['charged_s'],
                      fine_l2=norm(v-ref)/norm(ref),fine_iou=np.sum((v>=.35)&(ref>=.35))/np.sum((v>=.35)|(ref>=.35)),
                      l2=norm(mean-low)/norm(low),iou=np.sum((mean>=.35)&(low>=.35))/np.sum((mean>=.35)|(low>=.35)),
                      mean_move=norm(mean-m0))
                out.append(r);paths.append(r)
            path[a]=out
        for tag in receipt['lock']['comparisons']:
            l,r=tag.split('-')
            x,y=data[l],data[r]
            q=min(len(path[l]),len(path[r]))-1
            v=dict(object_id=obj,panel=group(i),contrast=tag,common=q,left=len(path[l])-1,right=len(path[r])-1)
            for key in ['fine_l2','fine_iou','l2','iou','raw_sse']:
                dif=path[l][-1][key]-path[r][-1][key]
                prefix=path[l][q][key]-path[r][q][key]
                v.update({key+'_prefix':prefix,key+'_suffix':dif-prefix,key+'_total':dif})
            matched.append(v)
            if tag in ('B-J','J-N','B-D'):
                gm=norm(x['guide']-y['guide'])
                if tag!='B-D':assert gm==0.
                cc=norm(x['candidates'][0]-y['candidates'][0]) if len(x['candidates']) and len(y['candidates']) else 0.
                pairs.append(dict(object_id=obj,panel=group(i),contrast=tag,guide_delta=gm,
                    first_candidate_delta=cc,mean_delta=norm(x['x']-y['x']),final_delta=norm(x['u']-y['u']),
                    first_accepted_delta=None if not q else
                       norm(next(v for z,v in zip([t for t in json.loads(str(x['trace_json']))[0] if t['n']==12],x['probes12']) if z['stage']=='details' and z['accepted'])-
                            next(v for z,v in zip([t for t in json.loads(str(y['trace_json']))[0] if t['n']==12],y['probes12']) if z['stage']=='details' and z['accepted'])),
                    common_accepted=q))
    for label,rows in [('orbit',orbit),('occupancy',switched),('mechanism',samples),('interventions',pairs),('path_materials',paths),('matched_steps',matched)]:
        save_csv(BASE/(label+'.csv'),rows)
    report=dict(objects=ND,rows=len(samples),max_field=max(s['field_max'] for s in samples),
       max_curvature=max(s['chi_curvature_rel'] for s in samples),comparable_steps=len(matched),details=len(orbit))
    write_json(BASE/'mechanism.json',as_json(report));print(report,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
