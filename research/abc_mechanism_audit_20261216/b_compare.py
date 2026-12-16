"""B1b varies only the cutoff. B1c uses the same material coordinates on both sides."""
from b_spectra import *

def threshold(certs,axis,cuts):
    matched=[];unaligned=[];fixed_loss=[]
    all_upper=[];loss=[]
    for s,tau in product(SOLVERS,TAUS):
        # Reuse each (D,X) without alteration. Evaluate both stated and L=0 penalties.
        for c in certs:
            if c['solver']!=s or c['background']!='sphere':continue
            all_upper.append(dict(certificate=c['certificate'],solver=s,tau=tau,trace=c['trace_D'],
                                   tail=c['tail'],prior=c['prior_term'],
                                   U_stated=c['trace_D']+(c['tail']+c['prior_term'])/tau**2,
                                   U_L0=c['trace_D']+c['tail']/tau**2))
    write('upper_by_tau',all_upper)
    for (s,g),(_,_,v,_) in axis.items():
        codes,dwell=planhash(s,g,'S2')
        qr=load(OUT/f'{s}_{g}_S2.npz')['qr_removed']
        for tau in TAUS:
            r=int(np.sum(v>=tau))
            assert r==np.sum(qr>=tau)
            lo=int(np.sum(v>=tau+EPS))
            hi=int(np.sum(v>=tau-EPS))
            row=dict(family=g,solver=s,plan=planid(g,s),echo_status=scope(s,g),S2_assembly='removed',
                     tau=tau,tau_sq=tau*tau,S2_rank=r,S2_rank_QR=int(np.sum(qr>=tau)),
                     S2_last=v[r-1],S2_next=v[r],S2_distance=min(v[r-1]-tau,tau-v[r]),
                     S2_rank_plus_tol=lo,S2_rank_minus_tol=hi,delta=EPS,S2_code_hash=codes,S2_dwell_hash=dwell)
            for kind in ('known','removed'):
                y,which=envelope(certs+cuts,s,'sphere',kind,tau)
                single,single_id=envelope(certs,s,'sphere',kind,tau)
                preserved,_=envelope(certs+cuts,s,'sphere',kind,tau,'with_prior')
                nat=envelope(certs,s,'sphere',kind,tau,'nominal')[0]
                arch=envelope(certs,s,'sphere',kind,tau,'archive')[0]
                lim=int(np.floor(y))
                caplo=int(np.floor(y-EPS))
                caphi=int(np.floor(y+EPS))
                prefix='S1_'+kind+'_'
                data=dict(U=y,floor=lim,certificate=which,cap_plus_tol=caphi,cap_minus_tol=caplo,
                          nearest_integer=abs(y-round(y)),to_next_integer=lim+1-y,
                          U_fixed=single,fixed_floor=int(np.floor(single)),fixed_id=single_id,
                          U_cuts_prior=preserved,cuts_prior_floor=int(np.floor(preserved)),
                          U_native=nat,U_archive=arch,native_floor=int(np.floor(nat)),archive_floor=int(np.floor(arch)),
                          S2_sigma_above_cap=v[lim],S2_sigma_excess=v[lim]-tau)
                row.update({prefix+k:x for k,x in data.items()})
                row['gap_'+kind]=r-lim
                row['gap_'+kind+'_low']=lo-caphi
                row['gap_'+kind+'_high']=hi-caplo
                row['gap_'+kind+'_fixed']=r-int(np.floor(single))
                row['gap_'+kind+'_cuts_prior']=r-int(np.floor(preserved))
                if row['echo_status']=='matched' and lo<=np.floor(single+EPS):
                    fixed_loss.append(dict(solver=s,family=g,plan=planid(g,s),tau=tau,S1_type=kind,S2=r,
                                     S1_floor=int(np.floor(single)),gap=r-int(np.floor(single)),
                                     cut_floor=lim,gap_with_cuts=r-lim,interpretation='not_separated_by_the_fixed_pair'))
                row['gap_'+kind+'_archive']=r-int(np.floor(arch))
                row['gap_'+kind+'_native']=r-int(np.floor(nat))
                if row['echo_status']=='matched' and lo<=caphi:
                    loss.append(dict(solver=s,family=g,plan=planid(g,s),tau=tau,S1_type=kind,S2=r,
                                     S1_floor=lim,gap=r-lim,interpretation='not_separated_by_this_certificate'))
            (matched if row['echo_status']=='matched' else unaligned).append(row)
    write('threshold',matched)
    write('threshold_unbalanced',unaligned)
    write('fixed_nonseparation',fixed_loss)
    if loss:write('nonseparation',loss)
    else:
        with (DATA/'B_nonseparation.csv').open('w') as out:
            out.write('solver,family,plan,tau,S1_type,S2,S1_floor,gap,interpretation\n')
    flagged=[x for x in loss if .9<=x['tau']<=1.1]
    if flagged:raise RuntimeError('Frozen condition for renewed certificate search was reached: '+str(flagged))
    print('Threshold comparison',len(matched),'matched rows;',len(loss),'nonpositive gaps;',len(flagged),'near 1',flush=True)
    return matched

def subspaces(axis):
    rows=[];pairs=[];responses=[];corr={}
    def cutoff(v,k):return (v[k-1]-v[k])/v[k-1]
    for g in FAMILIES:
        (a,x,sv,Vt),(b,y,su,Ut)=(axis[s,g] for s in SOLVERS)
        k0=int(min(np.sum(sv>=1),np.sum(su>=1)))
        (cr,dr),(cp,dp)=(planhash(s,g,'S2') for s in SOLVERS)
        scopes='same_code_and_dwell' if dr==dp and cr==cp else ('same_code_only' if cr==cp else 'different_commands')
        key=dict(family=g,RWG=planid(g,'RWG'),P7=planid(g,'P7'),comparison=scopes,
                 RWG_code_hash=cr,P7_code_hash=cp,RWG_dwell_hash=dr,P7_dwell_hash=dp)
        aa,ab=[load(OUT/f'{s}_{g}_S2.npz')['sphere_known'] for s in SOLVERS]
        dif=relative(ab,aa)
        if g=='plan':
            ref=record_of(ABS/'data/effects.csv',solver='P7',reference='RWG',layout='S2',background='sphere',GHz=0)
            assert abs(dif-float(ref['total']))<1.e-8 and abs(relative(b,a)-float(ref['J']))<1.e-8
        pairs.append(dict(**key,known_spectrum_rel=dif,removed_spectrum_rel=relative(su,sv),
                          known_A_rel=relative(b,a) if dr==dp and cr==cp else '',
                          removed_A_rel=relative(y,x) if dr==dp and cr==cp else '',
                          RWG_removed_rank=int(np.sum(sv>=1)),P7_removed_rank=int(np.sum(su>=1))))
        for requested in (20,40,k0):
            # Always keep the requested dimension. Also test a conservative cluster
            # extension through every adjacent relative gap under two per cent.
            k=requested
            while k<511 and min(cutoff(sv,k),cutoff(su,k))<.02:k+=1
            for kk in dict.fromkeys([requested,k]):
                V=Vt[:kk].T
                U=Ut[:kk].T
                angles=la.subspace_angles(V,U)
                PA=V@V.T
                PB=U@U.T
                fro=la.norm(PA-PB)
                spectral=np.sin(angles.max())
                assert abs(fro**2-2*np.sum(np.sin(angles)**2))<1e-8
                row=dict(**key,k_requested=requested,k=kk,extension=int(kk!=requested),
                         median_deg=np.rad2deg(np.median(angles)),max_deg=np.rad2deg(max(angles)),
                         gap_RWG=sv[kk-1]-sv[kk],relative_gap_RWG=cutoff(sv,kk),
                         gap_P7=su[kk-1]-su[kk],relative_gap_P7=cutoff(su,kk),
                         projection_op=spectral,projection_F=fro,projection_F_over_sqrt2k=fro/np.sqrt(2*kk))
                corr[g+'_'+str(kk)+'_angles_rad']=angles
                for source,target,mat,w,v,basis in [('RWG','P7',y,V,su,Ut),('P7','RWG',x,U,sv,Vt)]:
                    cross=la.svdvals(mat@w)
                    independent=la.svdvals(v[:,None]*(basis@w))
                    assert np.max(abs(cross-independent))<1.e-8
                    p=source+'_to_'+target+'_'
                    row.update({p+'sigma_min':cross[-1],p+'rank':int(np.sum(cross>=1)),
                                p+'rank_minus_tol':int(np.sum(cross>=1-EPS)),p+'rank_plus_tol':int(np.sum(cross>=1+EPS))})
                    corr[g+'_'+str(kk)+'_'+p+'singular']=cross
                    responses.extend(dict(family=g,k_requested=requested,k=kk,source=source,target=target,
                                          index=i+1,sigma=vv) for i,vv in enumerate(cross))
                rows.append(row)
    write('pairing',pairs)
    write('subspace',rows)
    write('transfer',responses)
    np.savez(OUT/'cross.npz',**corr)
    return rows
