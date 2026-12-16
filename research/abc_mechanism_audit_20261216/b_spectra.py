"""Pair each published integer with one schedule. Projection is applied after stacking."""
from b_bounds import *

def echo_table():
    book={}
    rows=[]
    by_scenario=[]
    for s,g,n in product(SOLVERS,FAMILIES,LAYOUTS):
        ident=planid(g,s)
        for f in TONES:
            c,w=commands()[s,g,n,f]
            ch,wh=cmdhash(c,w)
            z=powers(field(s,n,f),f,c)
            e=w@z/K
            dif=e/targets()[f]-1
            if g in FAMILIES[2:]:
                check=record_of(ABS/'data/echo_check.csv',plan=ident,solver=s,GHz=f/1000,complete=1)
                ref=np.array([float(check[k+n[-1]]) for k in ('first','sphere')])
                assert np.max(abs(e/ref-1))<1.e-10
            book[s,g,n,f]=dict(code_hash=ch,dwell_hash=wh,n_codes=len(w),sum_dwell=w.sum(),min_dwell=min(w),
                               max_dwell=max(w),first_power=e[0],sphere_power=e[1],first_error=dif[0],sphere_error=dif[1])
            for j in range(len(w)):
                rows.append(dict(solver=s,family=g,plan=ident,layout=n,MHz=f,position=j+1,
                                 code=code(c[j]),code_index=np.ravel_multi_index(tuple(c[j]),(3,)*8),dwell=w[j],
                                 first_power=z[j,0],sphere_power=z[j,1]))
            by_scenario.append(dict(solver=s,family=g,plan=ident,layout=n,MHz=f,**book[s,g,n,f],
                                    first_target=targets()[f][0],sphere_target=targets()[f][1]))
    write('schedule',rows)
    write('echo',by_scenario)
    return book

def odd(A):
    v=A.reshape(len(A),64,8)
    return ((v[:,:,:4]-v[:,:,7:3:-1])/np.sqrt(2)).reshape(len(A),256)

def validate(s,g,n,bg,kind,v,o,certs):
    ident=planid(g,s)
    rank=int(np.sum(v>=1))
    nodd=int(np.sum(o>=1))
    old=None
    if g in FAMILIES[2:]:
        old=record_of(ABS/'data/achieved.csv',solver=s,layout=n,plan=ident,background=bg,assembly=kind)
        if n=='S2':
            strict=record_of(ABS/'data/strict.csv',solver=s,plan=ident,background=bg,assembly=kind)
            archive=envelope(certs,s,bg,kind,1.,'archive')[0]
            assert int(strict['rank'])==rank and abs(archive-float(strict['upper']))<1e-7
            assert int(strict['cap'])==np.floor(archive) and abs(float(strict['sigma_next'])-v[int(strict['cap'])])<1e-7
            if kind!='soft':
                check=record_of(ABS/'data/rank_check.csv',solver=s,plan=ident,background=bg,assembly=kind)
                assert int(check['rank'])==rank and abs(float(check['sigma'])-v[int(check['cap'])])<1.e-7
    elif s=='RWG':
        source='previous_schedule' if g=='original' and bg=='sphere' else 'metrics'
        old=record_of(OLD/'data'/(source+'.csv'),solver=s,layout=n,schedule=g,background=bg,assembly=kind)
    if old:
        assert int(old['rank'])==rank and int(old['odd'])==nodd,(s,g,n,bg,kind,v[rank-1:rank+1],old)
        if 'last' in old:
            assert max(abs(float(old['last'])-v[rank-1]),abs(float(old['next'])-v[rank]))<1.e-7
        err=abs(float(old['norm'])-la.norm(v))/la.norm(v)
        assert err<1.e-7
    else:err=''
    return dict(solver=s,family=g,plan=ident,layout=n,background=bg,assembly=kind,rank=rank,odd=nodd,
                last=v[rank-1],next=v[rank],distance=min(v[rank-1]-1,1-v[rank]),
                at_1_minus=int(np.sum(v>=1-EPS)),at_1_plus=int(np.sum(v>=1+EPS)),archived_rank=(old or {}).get('rank',''),
                archived_norm_error=err)

def spectra(certs):
    summary=[];checks=[];details=[];axis={}
    for g,s,n in product(FAMILIES,SOLVERS,LAYOUTS):
        begin=time.monotonic()
        newer=fixed(s,g,n)
        meta=dict(solver=s,family=g,plan=planid(g,s),layout=n)
        if g in FAMILIES[:2] and s=='RWG':
            # These are the actual historical A,B, not refits to the newer port arrays.
            saved=load(HIST/f'RWG_{n}_{g}.npz')
            e,a,b=old=tuple(saved[k] for k in ('empty','sphere','B'))
            drift=[relative(x,y) for x,y in zip(newer,old)]
            assert max(drift)<1e-8
        else:
            e,a,b=newer
            drift=['','','']
        assert a.shape==e.shape==(1600,512) and b.shape==(1600,120)
        u,sv,_=la.svd(b,full_matrices=False)
        tol=1.e-6
        pr=int(np.sum(sv>tol*sv[0]))
        if n=='S2':assert pr==120
        if n=='S1':assert pr==96
        q,r,_=la.qr(b,mode='economic',pivoting=True)
        diag=abs(np.diag(r))
        aq=a-q[:,:pr]@(q[:,:pr].T@a)
        removed=a-u[:,:pr]@(u[:,:pr].T@a)
        soft=a-(u*(1.-1./np.sqrt(1.+sv*sv/3.)))@(u.T@a)
        for rtol in [1e-4,tol,1e-8,1e-10,max(b.shape)*np.finfo(float).eps]:
            rk=int(np.sum(sv>rtol*sv[0]))
            rkq=int(np.sum(diag>rtol*diag[0]))
            details.append(dict(**meta,relative_tol=rtol,rank_svd=rk,rank_qr=rkq,
                                 sigma_floor=sv[rk-1]/sv[0],sigma_first_out=sv[rk]/sv[0] if rk<len(sv) else ''))
        vq=la.svdvals(aq)
        store={'nuisance':sv,'qr_removed':vq}
        for bg,kind in SCENES:
            x=e if bg=='empty' else dict(known=a,removed=removed,soft=soft)[kind]
            if kind=='removed' and n=='S2':
                _,v,Vt=la.svd(x,full_matrices=False)
                store['Vt']=Vt
                axis[s,g]=(a,x,v,Vt)
            else:v=la.svdvals(x)
            o=la.svdvals(odd(x))
            label=bg+'_'+kind
            store[label]=v
            store[label+'_odd']=o
            summary.append(validate(s,g,n,bg,kind,v,o,certs))
        xp=store['sphere_removed']
        delta=relative(removed,aq)
        err=np.max(abs(vq-xp))
        nu=la.norm(b.T@removed)/(la.norm(b)*la.norm(removed))
        assert max(delta,nu,err)<1.e-6,(s,g,n,err,delta,nu)
        checks.append(dict(**meta,archive_empty=drift[0],archive_sphere=drift[1],archive_B=drift[2],
                         rows=len(b),columns=b.shape[1],selected=pr,largest=sv[0],smallest=sv[-1],rel_smallest=sv[-1]/sv[0],
                         projected_QR_vs_SVD=delta,max_abs_sigma_QR_vs_SVD=err,orth_rel=nu,
                         rec_sec=time.monotonic()-begin))
        np.savez(OUT/f'{s}_{g}_{n}.npz',**store)
        print(s,g,n,'ranks',[row['rank'] for row in summary[-4:]],'B rank',pr,flush=True)
    write('full_rank',summary)
    write('projection',checks)
    write('rank_tolerance',details)
    return summary,axis

def scope(s,g):
    if s=='P7' and g in FAMILIES[:2]:return 'fixed_unbalanced'
    return 'matched'
def planmap(certs,summary,echo):
    entries=[]
    slim=[]
    for s,g in product(SOLVERS,FAMILIES):
        echo_rows=[echo[s,g,n,f] for n,f in product(LAYOUTS,TONES)]
        worst=max(abs(d[k]) for d in echo_rows for k in ('first_error','sphere_error'))
        assert (scope(s,g)=='matched')==(worst<1.e-9)
        codehash,dwellhash=planhash(s,g,'S2')
        for bg,kind in SCENES:
            rows=[next(x for x in summary if x['solver']==s and x['family']==g and x['layout']==n
                       and x['background']==bg and x['assembly']==kind) for n in LAYOUTS]
            s1,s2=rows
            nominal=envelope(certs,s,bg,kind,1.,'nominal')
            arch=envelope(certs,s,bg,kind,1.,'archive')
            best=envelope(certs,s,bg,kind,1.)
            tight=int(np.floor(best[0]+EPS))
            v=load(OUT/f'{s}_{g}_S2.npz')[bg+'_'+kind]
            doc=dict(family=g,plan=s2['plan'],solver=s,echo_status=scope(s,g),background=bg,assembly=kind,
                     S2_code_hash=codehash,S2_dwell_hash=dwellhash,all_MHz='2700 3000 3150 3500',
                     max_abs_echo_error=worst,S1_actual=s1['rank'],S1_U_native=nominal[0],S1_floor_native=int(np.floor(nominal[0])),
                     S1_U_archive=arch[0],S1_floor_archive=int(np.floor(arch[0])),
                     S1_U=best[0],S1_floor=int(np.floor(best[0])),S1_floor_guard=tight,chosen=best[1],
                     S2_rank=s2['rank'],S2_odd=s2['odd'],S2_last=s2['last'],S2_next=s2['next'],
                     S2_sigma_above_cap=v[tight],S2_minus_floor=s2['rank']-tight)
            slim.append(doc)
            for f in TONES:
                properties={f'{n}_{k}_tone':x for n in LAYOUTS for k,x in echo[s,g,n,f].items()}
                entries.append(dict(**doc,MHz=f,**properties))
    write('plan_map',entries)
    write('summary',slim)
