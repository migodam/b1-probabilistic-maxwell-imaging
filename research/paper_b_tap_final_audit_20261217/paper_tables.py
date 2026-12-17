"""Paper-ready summaries and independent audit trails. Reads saved spectra and witnesses."""
from bounds import envelope,boundfile
from pb_ops import *
from abl_ranks import NAMES

def light(path):
    with np.load(path) as z:return {k:z[k] for k in z.files if k not in ['A','B','F'] and not k.endswith(('_V','_X','_D'))}
CASES=('RWG','P7','J18','J22','C0','C03','F18','F22')
def key(c):return c.replace('J','F')
def plan(c):
    if c.startswith('J'):return key(c)+'_common'
    return name(definition(c)[0])
def info(c):return dict(case=c,solver=definition(key(c))[0],schedule=plan(c),chi_real=1.5,chi_loss=.3*int(c=='C03'),p=1024 if c.startswith('C') else 512)
def split(y,m,n):
    v=y[m+'_energy'][:n]
    return dict(real_dominant=int(sum(v>.5+1e-8)),loss_dominant=int(sum(v<.5-1.e-8)),balanced=int(sum(abs(v-.5)<=1.e-8)),
        real_energy=float(v.sum()),loss_energy=float(n-v.sum()),basis_degenerate_pairs=int(np.sum(np.abs(np.diff(y[m][:n]))<=1.e-8*y[m][:n-1])))
def local(x,m,t):
    n,l,b=summary(x[m],t)
    return dict(count=n,odd=summary(x[m+'_odd'],t)[0],last=l,next=b)
def sigmas(x,kn,el):
    return dict(sigma_cap_kn_plus1=x['removed'][kn],sigma_cap_el_plus1=x['removed'][el])
def terms(zin,mode,env):
    # Threshold-specific cut winner. Direct checks are separate from the guard for flooring.
    b=env['basis'];k=env['k']
    return dict(upper=env['upper'],cap=env['cap'],native_upper=env['native'],basis=b,k=k,tail=env['tail'],prior=env['prior'],
       check_error=zin[b+'_checks'][:,k].max(),all_states=26244)
def spec_rows(case,n,x):
    rr=[]
    for m in ('empty',*MODES):
        odd=x[m+'_odd']
        for j,s in enumerate(x[m]):
            z=dict(case=case,layout=n,background='empty' if m=='empty' else 'sphere',assembly='known' if m=='empty' else m,
                   parameters=len(x[m]),j=j+1,s=s,odd_s=odd[j] if j<len(odd) else '')
            if m+'_energy' in x:z['real_energy_fraction']=x[m+'_energy'][j]
            rr.append(z)
    return rr
def tables():
    spec=[];qcs=[];candidates=[];caps=[];support=[];timings=[]
    real=[];t1=[];comp=[];high=[];ablation=[];archive=[];byplan=[];diag=[]
    prev=csvrows(ABC/'data/B_summary.csv')
    for c in CASES:
        s=key(c)
        Z=light(boundfile(s))
        X,Y=[light(rankpath(c,n)) for n in LABEL]
        for n,x in zip(LABEL,[X,Y]):
            spec.extend(spec_rows(c,n,x));qcs.append(dict(id=c,**json.loads(str(x['meta']))))
        if c==s or c.startswith('J'):
            if not c.startswith('F'):
                timings.append(dict(case=s,**json.loads(str(Z['elapsed']))))
                for b in MODES:
                    diag.append(json.loads(str(Z[b+'_meta'])))
                    for k in Z['cut']:
                        for i,f in enumerate(TONES):
                            best=Z[b+'_best'][i,k]
                            support.append(dict(case=s,basis=b,k=k,MHz=f,verified_states=6561,word=code(CODES[Z[b+'_code'][i,k]]),
                                unit_tail=best,direct_tail=Z[b+'_direct'][i,k],abs_err=Z[b+'_checks'][i,k],
                                X_tail=Z[b+'_prior'][k],guard=1.e-6))
        thresholds=(1.,2.,3.) if c.startswith('C') else (TAUS if c in ('RWG','P7','J22') else (1.,))
        for t in thresholds:
            R={m:envelope(Z,m,t,candidates if not c.startswith('F') else None,s) for m in MODES}
            kn,el=R['known']['cap'],R['removed']['cap']
            re=local(Y,'removed',t)
            z=info(c)
            common=dict(**z,tau=t,threshold_db=20*np.log10(t),S2_eliminated=re['count'],S2_eliminated_odd=re['odd'],
                S1_known_bound=R['known']['upper'],cap_kn=kn,k_kn=R['known']['k'],
                S1_eliminated_bound=R['removed']['upper'],cap_el=el,k_el=R['removed']['k'],basis_el=R['removed']['basis'],
                margin_kn=re['count']-kn,margin_el=re['count']-el,**sigmas(Y,kn,el),S2_eliminated_last=re['last'],
                S2_eliminated_next=re['next'],sigma_kn_over_threshold=Y['removed'][kn]/t,states=4*len(CODES))
            if c in ('RWG','J22','P7'):high.append(common)
            for m in MODES:
                e=R[m];b=e['cap']
                a=local(X,m,t);y=local(Y,m,t)
                assert a['count']<=b and e['upper']<=e['native']+1.e-8
                if not c.startswith('F'):
                    caps.append(dict(case=s,tau=t,assembly=m,**terms(Z,m,e)))
                row=dict(**z,background='sphere',tau=t,assembly=m,S1_plan=a['count'],S1_odd=a['odd'],
                    S1_bound=e['upper'],cap=b,S2_plan=y['count'],S2_odd=y['odd'],S2_last=y['last'],S2_next=y['next'],
                    margin=y['count']-b,S2_sigma_same_mode_cap_plus1=Y[m][b],S2_eliminated=re['count'],
                    cap_kn=kn,cap_el=el,**sigmas(Y,kn,el),eliminated_margin_known=re['count']-kn,eliminated_margin_removed=re['count']-el,
                    row_sigma_at_kn_cap_plus1=Y[m][kn],row_sigma_at_el_cap_plus1=Y[m][el],
                    k=e['k'],basis=e['basis'],native_upper=e['native'],tail=e['tail'],prior=e['prior'],states=26244,
                    S1_B_rank=json.loads(str(X['meta']))['B_rank'],S2_B_rank=json.loads(str(Y['meta']))['B_rank'])
                if c.startswith('C'):
                    row.update(split(Y,m,y['count']))
                    assert row['balanced']+row['real_dominant']+row['loss_dominant']==y['count']
                    comp.append(row)
                elif t==1:
                    if c in ('RWG','P7'):
                        t1.append(row)
                        rr=[r for r in prev if r['plan']==plan(c) and r['solver']==c and r['background']=='sphere' and r['assembly']==m]
                        assert len(rr)==1
                        r=rr[0]
                        assert (a['count'],y['count'],y['odd'])==tuple(int(r[k]) for k in ('S1_actual','S2_rank','S2_odd'))
                        archive.append(dict(solver=c,schedule=plan(c),assembly=m,S1_bound_archive=r['S1_U'],S1_bound_recomputed=e['upper'],
                           archive_cap=r['S1_floor_guard'],cap=b,S1_rank_diff=a['count']-int(r['S1_actual']),S2_rank_diff=y['count']-int(r['S2_rank']),
                           odd_diff=y['odd']-int(r['S2_odd']),last_abs_diff=abs(float(r['S2_last'])-y['last']),source=ABC.name+'/data/B_summary.csv'))
                    elif c.startswith('J'):real.append(row)
                    else:byplan.append(row)
    E=csvrows(DATA/'E2_ablation_echo.csv')
    for n in NAMES:
        x=light(rankpath('ABL',n))
        meta=json.loads(str(x['meta']));qcs.append(dict(id='ABL',**meta))
        spec.extend(spec_rows('ABL',n,x))
        if n=='S2':
            for k in ['empty',*MODES]:assert relative(x[k],light(rankpath('RWG',n))[k])<1.e-10
        echo=[r for r in E if r['layout']==n]
        rr=dict(layout=n,schedule='locked_plan',schedule_layout='S2',edges=1968,tau=1.,B_rank=meta['B_rank'],
            matched_tones=sum(int(r['fixed_equal']) for r in echo),possible_on_support=sum(int(r['support_feasible_if_reweighted']) for r in echo),
            worst_first_dB=max(abs(float(r['first_dB'])) for r in echo),worst_ball16_dB=max(abs(float(r['ball16_dB'])) for r in echo))
        for m in ('empty',*MODES):
            for k,v in local(x,m,1.).items():rr[m+'_'+k]=v
        ablation.append(rr)
    for name0,v in [('E1_converged_certs',real),('E1_first_attempt_certs',byplan),('E2_unified_table1',t1),('E2_unified_ablation',ablation),
       ('E2_archive_agreement',archive),('E3_high_tau',high),('E4_lossy_certs',comp),('local_spectra',spec),('jacobian_checks',qcs),('certificate_cuts',candidates),
       ('certificate_winners',caps),('certificate_support',support),('certificate_checks',diag),('certificate_cost',timings)]:write(name0+'.csv',v)
def echoes():
    audit=[];commands=[];costs=[];seps=[]
    for c in ('RWG','P7','J18','J22','F18','F22'):
        tag=key(c);scheme=plan(c)
        doc={} if c in ('RWG','P7') else json.loads((OUT/(scheme+'.json')).read_text())
        if doc:costs.append(dict(case=c,**doc['cost']))
        for f in TONES:
            ref=targets()[f]
            rec=doc.get(str(f),{})
            t=np.array(rec.get('target',ref))
            for n in LABEL:
                y=field(tag,n,f)
                u,w=schedule(scheme,n,f);P=powers(y,f,u)
                z=w@P/20
                row=dict(case=c,solver=tag,schedule=scheme,layout=n,MHz=f,first_orig=ref[0],ball16_orig=ref[1],first_goal=t[0],ball16_goal=t[1],
                 first=z[0],ball16=z[1],first_target_rel=t[0]/ref[0]-1,ball16_target_rel=t[1]/ref[1]-1,error=float(np.max(abs(z/t-1))),
                 codes=len(w),dwell=w.sum(),min=w.min(),max=w.max(),effective_codes=w.sum()**2/(w@w),policy=rec.get('rule','historical'),
                 support=rec.get(n,{}).get('policy','archive'))
                assert row['error']<1e-7,row
                if doc:
                    row.update(full_hull_gap=rec[n]['full_hull_gap'],locked_support_gap=rec[n]['fixed_hull_gap'],words_retained=rec[n]['n_old'])
                if c.startswith('J'):
                    a=rec[n];v=np.asarray(a['normal']);q=np.asarray(a['normal_power'])
                    row.update(v1=v[0],v2=v[1],vmax=v@q,v_goal=v.sum(),lower=a['signed_lb'],common_lower=rec['dual_lower'],
                        gap_to_lower=rec['excess'],historical_pair='infeasible' if rec['dual_lower']>0 else 'feasible')
                    for i,idx in enumerate(a['facet_idx']):
                        seps.append(dict(case=c,layout=n,MHz=f,slot=i+1,word=code(CODES[idx]),dwell=20-19*FLOOR if i==0 else FLOOR))
                audit.append(row)
                for j,(word,dw,pow0) in enumerate(zip(u,w,P)):
                    commands.append(dict(case=c,layout=n,MHz=f,schedule=scheme,slot=j+1,word=code(word),dwell=dw,first=pow0[0],ball16=pow0[1]))
    write('echo_audit.csv',audit);write('commands.csv',commands);write('E1_separating_designs.csv',seps);write('E1_echo_cost.csv',costs)
def checks():
    write('E1_F3_replay.csv',[json.loads((OUT/'F3_replay.json').read_text())])
    rows=[]
    for p in sorted((OUT/'fields').glob('*.npz')):
        if p.stem.startswith('ABL'):continue
        with np.load(p) as y:a=json.loads(str(y['meta']))
        rows.append(a)
    assert len(rows)==112
    write('field_costs.csv',rows)
if __name__=='__main__':
    tables();echoes();checks()
