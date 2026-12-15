"""Compare sealed input, field and result files; report q-plane and cost diagnostics."""
from common_em import *
from score_em import yf,rel
from acquire_em import field_path,noise
from contacts import legal_loads,controls
from yee import Yee
from estimate_em import estimate,tangent,retract,wave,IDX
from check_fields import CHECK
from numpy.linalg import norm
from time import perf_counter
import itertools


def pick(rows,g,f,board=None):
    return [r for r in rows if r['grid']==g and float(r['frequency_ghz'])==f
            and (board is None or r['layout']==board)]


def replay_endpoint(g,f,b,zy):
    """Re-run the estimator with *only* the legal wave packet, then compare with disk."""
    oid=case(g,f,b)
    legal=load(LEGAL/(oid+'.npz'))
    assert set(legal)=={'clean','noisy','za','zb','loads','extra_p','extra_q'}
    assert all(np.allclose(legal[k],v,rtol=0,atol=1e-14) for k,v in legal_loads(f).items())
    assert np.allclose(legal['noisy']-legal['clean'],1.e-4*noise(f),rtol=0.,atol=1e-14)
    fitted=load(END/(oid+'.npz'))
    rows=[]
    for view,method in itertools.product(('clean','noisy'),('svd','sp','multi')):
        x,m=estimate(legal,view,method)
        ref=lambda k:fitted[view+'_'+method+'_'+k]
        keys=('U','fit','S','hold_p','hold_q')
        drift=max(rel(x[k],ref(k)) for k in keys)
        # Independent central difference for all ten tangent generators.
        test=''
        if method!='svd':
            M=ref('M');y=legal['loads']
            h=1.e-6
            fd=np.array([((wave(retract(M,d),y)-wave(retract(M,-d),y))[:,*IDX]/(2*h)).ravel()
                         for d in h*np.eye(10)]).T
            test=rel(tangent(M,y),fd)/100
        rows.append(dict(observation_id=oid+'__'+view,method=method,rerun_max_rel_pct=drift,
                         relative_tangent_error=test,est_env_pct=rel(ref('U'),zy)))
    truth=load(TRUTH/(oid+'.npz'))
    for state in (*CAL,*EXT,'bare','feed'):
        file=field_path(g,f,state if state in ('bare','feed') else b,state)
        with np.load(file) as a:S=a['S']
        target=legal['clean'][CAL.index(state)] if state in CAL else truth[state]
        assert np.array_equal(S,target)
    return rows


def fixed_plane(g,f,b,mesh):
    """An optimistic lower bound over all state-independent complex 2x2 admittances."""
    _,za,zb,*_=controls(f)
    vs=[];qs=[];P=mesh.pads
    for state in CAL:
        with np.load(field_path(g,f,b,state)) as fields:
            E=fields['E']
        vp=P['p'].T@E
        vq=P['q'].T@E
        iq=(vp-vq)/(zb if state=='series' else za)
        vs.append(vq);qs.append(iq)
    v=np.hstack(vs);q=np.hstack(qs)
    Y=np.linalg.lstsq(v.T,q.T,rcond=None)[0].T
    err=100*norm(Y@v-q)/norm(q)
    return dict(fixed_q_ls_pct=err,fixed_q_design_cond=np.linalg.cond(v))


def inventory():
    """The exact relative paths required for archive replay, excluding build caches."""
    files=[]
    def add(x,tag):
        p=RUN/x
        files.append(dict(relative_path=x,usage=tag,bytes=p.stat().st_size))
    for g,f in itertools.product(PRIMARY,FREQ):
        base=case(g,f,'log')
        for ext in ('.csv','_timing.csv'):add(base+ext,'clock_and_fields')
        for row in read_csv(RUN/(base+'.csv')):add(row['field_file'],'state_fields')
        check='auxiliary/'+case(g,f,'checks')+'.csv'
        add(check,'auxiliary_index')
        for row in read_csv(RUN/check):add(row['file'],'auxiliary_fields')
        for board in CONFIG:
            name=case(g,f,board)
            for tag in ('legal','truth','predictions'):
                add(tag+'/'+name+'.npz',tag)
            add('predictions/'+name+'.csv','prediction_metadata')
    assert len({r['relative_path'] for r in files})==len(files)==522
    save_csv(TABLES/'PACK_FILES.csv',files)


def summarize(grids=PRIMARY):
    duration=perf_counter()
    data=read_csv(TABLES/'results.csv');fields=read_csv(TABLES/'field_index.csv')
    audit=read_csv(TABLES/'field_audit.csv');aux=read_csv(TABLES/'auxiliary.csv')
    batch=read_csv(TABLES/'batch_timing.csv')
    all_rows=[];reference=[];cost=[]
    for g in grids:
        field=[r for r in fields if r['grid']==g]
        times=[r for r in batch if r['grid']==g]
        auxg=[r for r in aux if r['grid']==g]
        assert len(field)==108 and len(times)==3 and len(auxg)==9
        caltimes=[sum(float(k['elapsed_s']) for k in pick(field,g,f,b) if k['state'] in CAL)
             for f,b in itertools.product(FREQ,CONFIG)]
        holdtimes=[sum(float(k['elapsed_s']) for k in pick(field,g,f,b) if k['state'] in EXT)
             for f,b in itertools.product(FREQ,CONFIG)]
        cost.append(dict(grid=g,field_count=len(field),min_edges=min(int(r['unknowns']) for r in field),
                   max_edges=max(int(r['unknowns']) for r in field),wall_sum_s=sum(float(k['wall_s']) for k in times),
                   cpu_sum_s=sum(float(k['cpu_s']) for k in times),cal6_median_s=np.median(caltimes),
                   cal6_min_s=min(caltimes),cal6_max_s=max(caltimes),hold2_median_s=np.median(holdtimes),
                   aux_s=sum(float(r['elapsed_s']) for r in auxg),
                   aux_cpu_s=sum(float(r['cpu_s']) for r in auxg),
                   peak_rss_mib=max(float(r['rss_mib']) for r in field+auxg),
                   **{method+'_ms':np.median([float(r['elapsed_s'])*1e3 for r in data
                        if r['method']==method and r['grid']==g]) for method in ('svd','sp','multi')}))
        probes={k:Yee(g,k) for k in ('slot','wall')}
        for f,b in itertools.product(FREQ,CONFIG):
            env='slot' if b=='slot' else 'wall'
            zy=load(CHECK/(case(g,f,env)+'.npz'))['Y']
            endpoints=replay_endpoint(g,f,b,zy)
            all_rows.extend(endpoints)
            dr=pick(data,g,f,b)
            cle,noi=[next(r for r in dr if r['view']==view and r['method']=='multi') for view in ('clean','noisy')]
            checks=pick(audit,g,f,b)
            off=next(r for r in checks if r['state']=='off')
            assert all(r['state'] in (*CAL,*EXT,'isolation') for r in checks)
            peak=max([r for r in checks if r['state'] in CAL],key=lambda r:float(r['relation_change_from_off_pct']))
            apparent=next(r for r in endpoints if r['observation_id'].endswith('clean') and r['method']=='multi')
            reference.append(dict(grid=g,frequency_ghz=f,layout=b,
               noisy_root_status=noi['root_status'],**{k:cle[k] for k in ('observation_id','matched_feed_s21_db','raw_s21_db','leak_max_db',
                   'root_status','fit_pct','series_pct','y_pct','s_pct','hold_p_pct','hold_q_pct')},
               **{'noisy_'+k:noi[k] for k in ('fit_pct','y_pct','hold_p_pct','hold_q_pct')},
               env_bare_pct=off['env_bare_pct'],est_env_pct=apparent['est_env_pct'],
               app_off_bare_pct=off['isolated_relation_pct'],app_off_env_pct=off['env_relation_pct'],
               max_app_change_pct=peak['relation_change_from_off_pct'],max_app_state=peak['state'],
               max_q_cond=max(float(r['q_voltage_cond']) for r in checks if r['state'] in CAL),
               **fixed_plane(g,f,b,probes[env]),
               flux_off_mW_a1=1000*float(off['flux_a1']),connector_off_mW_a1=1000*float(off['connector_a1'])))
    save_csv(TABLES/'endpoint_replay.csv',all_rows)
    save_csv(TABLES/'reference.csv',reference)
    save_csv(TABLES/'cost.csv',cost)
    if tuple(grids)==tuple(PRIMARY):inventory()
    print('observations checked',len(reference)*2,'endpoints',len(all_rows),
          'largest same-host rerun drift %',max(r['rerun_max_rel_pct'] for r in all_rows),
          'largest differential error',max(float(r['relative_tangent_error'] or 0) for r in all_rows),
          'elapsed',perf_counter()-duration)


if __name__=='__main__':summarize()
