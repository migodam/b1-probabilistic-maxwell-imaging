"""Offline independent scoring of all frozen RF endpoints and integer witnesses."""
from common_rf import *
from bm import verify_upper,verify_grounded
from intrinsic import sym
from numpy.linalg import norm,solve
from collections import defaultdict
from itertools import product


def rel(x,y):
    return 100*norm(x-y)/max(norm(y),1e-250)


def apply(M,U):
    n=len(M)//2
    b=M[:n,:n]@U+M[:n,n:]
    c=M[n:,:n]@U+M[n:,n:]
    return solve(c.swapaxes(-1,-2),b.swapaxes(-1,-2)).swapaxes(-1,-2)


def inverse_action(M,W):
    n=len(M)//2
    return solve(M[:n,:n]-W@M[n:,:n],W@M[n:,n:]-M[:n,n:])


def exact_scores(C,seq):
    """Prove discrete optimality on the stored binary64 weights by Python-integer DP."""
    n=len(C)
    I,J=np.nonzero(np.triu(C,1))
    weights={(int(i),int(j)):float(C[i,j]).as_integer_ratio() for i,j in zip(I,J)}
    assert all(min(j-i,n-(j-i))<=2 for i,j in weights)
    D=max(d for v,d in weights.values())
    edge={(i,j):v*(D//d) for (i,j),(v,d) in weights.items()}
    # Transfer a two-symbol window while fixing the initial pair.
    ans=None
    for b in [1,-1]:
        tab={(1,b):edge.get((0,1),0)*b}
        for k in range(2,n):
            new={}
            for q,r in product([1,-1],repeat=2):
                choices=[value+r*(q*edge.get((k-1,k),0)+p*edge.get((k-2,k),0))
                         for (p,a),value in tab.items() if a==q]
                if choices:new[q,r]=max(choices)
            tab=new
        best=max(value+edge.get((0,n-2),0)*p+edge.get((0,n-1),0)*q+
                 b*q*edge.get((1,n-1),0) for (p,q),value in tab.items())
        ans=best if ans is None else max(ans,best)
    vals={name:sum(v*int(s[i])*int(s[j]) for (i,j),v in edge.items()) for name,s in seq.items()}
    assert all(q<=ans for q in vals.values())
    return {name:int(q==ans) for name,q in vals.items()},2*ans/D


def orientation(s,truth,parts):
    diff=s*truth
    wrong=sum(min(sum(diff[p]!=1),sum(diff[p]!=-1)) for p in parts)
    return int(np.all(diff==diff[0])),int(wrong==0),int(wrong)


def score_case(meta,p,y,w,target,loads,gt,base):
    idx=int(meta['idx'])
    def get(key):return p[str(idx)+'_'+key]
    graph=meta['graph']; m=int(meta['mult']); C=get('C')
    total=float(meta['weight']);tiny=1.e-9*total
    for label in ('r2','r4','round','exact'):
        tag=label+'_'
        upper=verify_upper(C,get(tag+'dual_factor'),get(tag+'dual_int'),float(meta[tag+'scale']))
        assert upper==float(meta[tag+'upper'])
    for name in ('r2','r4'):
        V=get(name+'_V')
        obj=np.sum(V*(C@V))
        assert max(abs(np.sum(V**2,axis=1)-1))<1.e-12
        assert abs(obj-float(meta[name+'_value']))<tiny
        assert obj<=float(meta['bm_upper'])+tiny
        assert np.all(np.diff(get(name+'_trace'))>=-tiny)
    signs={key:get('s_'+key) for key in ('bm','dp','old')}
    for tag in ('r2','r4'):
        signs[tag]=get(tag+'_s')
        signs[tag+'_first']=get(tag+'_principal')
    exact,best=exact_scores(C,signs)
    assert abs(float(meta['dp_obj'])-best)<tiny
    assert best<=min(float(meta['bm_upper']),float(meta['exact_upper']))+tiny
    for name in ('bm','dp'):
        margin=verify_grounded(C,signs[name],get(name+'_ground_factor'))
        assert int(margin>0)==int(meta[name+'_strict'])
        if margin>0:assert exact[name]==1
    n=len(C);L=get('L');D=gt['frame'][n:,n:]/np.sqrt(2.)
    corr=(D.conj().T@L)/(norm(D,axis=0)[:,None]*norm(L,axis=0)[None,:])
    alignment=np.real(np.diag(corr));true=np.where(alignment>=0,1.,-1.)
    two_parts=graph in ('split','stale')
    ds=np.ones(n);ds[1:33]=-1.
    parts=[ds>0,ds<0] if two_parts else [np.ones(n,bool)]
    eps=gt['eps']*m; e=eps[-1]-eps[0]
    report=dict(label_agreement=int(sum(np.argmax(abs(corr),axis=0)==np.arange(n))),
        min_alignment=min(abs(alignment)),standard_snr_db=20*np.log10(norm(w-eps[:-1])/norm(eps[:-1])),
        target_snr_db=20*np.log10(norm(target-w[0]-e)/norm(e)),physical_components=len(parts),
        dp_checked=exact['dp'],bm_bound_gap=(float(meta['bm_upper'])-best)/total,
        sdp_lower_minus_discrete=(max(float(meta['r2_value']),float(meta['r4_value']),best)-best)/total,
        best_upper_gap=(min(float(meta['bm_upper']),float(meta['exact_upper']))-best)/total)
    for name,s in signs.items():
        full,quotient,wrong=orientation(s,true,parts)
        report.update({name+'_opt':exact[name],name+'_global':full,name+'_component':quotient,
                 name+'_wrong':wrong,name+'_regret':max(0.,(best-s@(C@s))/total)})
    for name in ('native','raw','bm','dp'):
        tag='bm' if name=='dp' and int(meta['shared']) else name
        u=get(tag+'_u');h=get(tag+'_h')
        if name in ('bm','dp'):
            M=get(tag+'_M')
            v0=sym(inverse_action(M,w[0]));v1=sym(inverse_action(M,target))
            check_h=apply(M,v1+loads)
            report.update({name+'_inverse_replay':rel(v1-v0,u),name+'_wave_replay':rel(check_h,h)})
            tr=get(tag+'_trace')
            assert np.all(np.diff(tr)<0)
            assert abs(tr[-1]-float(meta[name+'_fit']))<1.e-6*max(norm(w),1)
        alt=gt['u']*ds[:,None]*ds
        err=rel(u,gt['u'])
        report.update({name+'_u_pct':err,name+'_q_pct':min(err,rel(u,alt)) if two_parts else err,
                name+'_held_pct':rel(h[0],gt['held'][0]),name+'_cross_pct':rel(h[1],gt['held'][1])})
    if two_parts:
        M=gt['frame']; flipped=M*np.tile(ds,2)
        true_y=y.copy();true_y[-1]=base['bridge_y'][2]
        both=apply(flipped,alt+loads)
        report.update(ambiguity_standard_pct=rel(apply(flipped,true_y),apply(M,true_y)),
           ambiguity_target_pct=rel(apply(flipped,alt),apply(M,gt['u'])),
           ambiguity_material_pct=rel(alt,gt['u']),ambiguity_hold_pct=rel(both[0],gt['held'][0]),
           ambiguity_cross_pct=rel(both[1],gt['held'][1]))
        assert max(report[k] for k in ('ambiguity_standard_pct','ambiguity_target_pct','ambiguity_hold_pct'))<1.e-8
    return report


def aggregate(rows):
    out=[]
    measures=('standard_snr_db','target_snr_db','native_u_pct','raw_u_pct','bm_u_pct','bm_q_pct','dp_u_pct',
          'native_held_pct','raw_held_pct','bm_held_pct','dp_held_pct','native_cross_pct','bm_cross_pct','dp_cross_pct',
          'r2_regret','r4_regret','bm_regret','bm_bound_gap','best_upper_gap','sdp_lower_minus_discrete',
          'bm_sign_s','bm_solve_s','bm_total_s','dp_sign_s','dp_raw_s','dp_total_s','native_s','bm_frame_cond',
          'bm_second_slack','label_agreement','min_alignment','bm_defect','ambiguity_material_pct','ambiguity_cross_pct')
    counts=('r2_first_opt','r2_opt','r4_first_opt','r4_opt','old_opt','bm_opt','dp_opt','shared','bm_strict',
            'dp_strict','bm_global','bm_component','dp_global','dp_component','old_global')
    grouped=defaultdict(list)
    for r in rows: grouped[(r['frequency_ghz'],r['graph'],r['mult'])].append(r)
    for (f,g,m),v in grouped.items():
        assert len(v)==len(set(r['dut'] for r in v))==15
        rec=dict(frequency_ghz=f,graph=g,mult=m,N=len(v))
        for key in measures:
            if key not in v[0]:continue
            a=[float(r[key]) for r in v]
            rec[key+'_med']=np.median(a)
            rec[key+'_max']=max(a)
        for key in counts:rec[key+'_n']=sum(int(r[key]) for r in v)
        for metric in ('u_pct','held_pct','cross_pct'):
            rec['bm_better_native_'+metric]=sum(r['bm_'+metric]<r['native_'+metric] for r in v)
        rec['bm_cap_n']=sum(r['bm_stop']=='cap' for r in v)
        rec['label_all_n']=sum(r['label_agreement']==64 for r in v)
        rec['cert_but_wrong_n']=sum(int(r['bm_strict']) and not int(r['bm_global']) for r in v)
        out.append(rec)
    return out


def run():
    if not all((PRED/(obs+'.csv')).exists() and (PRED/(obs+'.npz')).exists() for obs,_,_ in records()):
        raise RuntimeError('Finish every RF acquisition before scoring')
    results=[]
    truth=RUN/'truth'
    with (truth/'p3_prior.csv').open() as f:
        old={(r['observation_id'],r['graph'],r['noise_multiplier']):r for r in csv.DictReader(f)}
    prior=[]
    for obs,dut,f in records():
        with (PRED/(obs+'.csv')).open() as stream:meta=list(csv.DictReader(stream))
        with np.load(LEGAL/(obs+'.npz')) as z:base=dict(z)
        with np.load(truth/(obs+'.npz')) as z:gt=dict(z)
        with np.load(PRED/(obs+'.npz')) as z:p=dict(z)
        for row,(g,m,y,w,target,loads) in zip(meta,conditions(base),strict=True):
            assert row['observation_id']==view(obs,g,m)
            row.update(score_case(row,p,y,w,target,loads,gt,base))
            if (obs,g,str(m)) in old:
                ref=old[obs,g,str(m)]
                prior.append(dict(observation_id=row['observation_id'],graph=g,
                    parent_u=float(ref['parameter_pct']),current_u=row['dp_u_pct'],
                    parent_h=float(ref['held_pct']),current_h=row['dp_held_pct'],
                    delta_u_pp=row['dp_u_pct']-float(ref['parameter_pct']),
                    delta_h_pp=row['dp_held_pct']-float(ref['held_pct'])))
            results.append(row)
        print(obs,len(results),flush=True)
    assert len(results)==600 and len(prior)==128
    write(HERE/'results.csv',results)
    write(HERE/'summary.csv',aggregate(results))
    write(HERE/'p3_replay.csv',prior)

if __name__=='__main__':run()
