"""Re-score public arrays without model cache; --waves also re-solves all primary endpoints."""
from inversion import *
from collections import Counter

def records(s):
    with (OUT/s).open() as f:return list(csv.DictReader(f))
def near(x,y,tol=1.e-8):
    np.testing.assert_allclose(x,np.asarray(y,complex if np.iscomplexobj(y) else float),rtol=tol,atol=tol*1e-3)
def holdout(h,h0,p):
    return float(np.sqrt(np.sum(abs(h-p)**2)/np.sum(abs(h-h0)**2)))
def main(waves):
    t=time.perf_counter()
    a=np.load(OUT/'parents.npz')
    valid=0;replay=[];paired={};noise=[];counts={};delta=[]
    fits=records('fit_log.csv'); scores=records('scores.csv')
    assert len(fits)==len(scores)==96
    summary=records('medians.csv');diag=records('fixtures.csv')
    des=setup()
    assert des['mixed']==json.loads((OUT/'selection.json').read_text())['designs']['mixed']
    gap=[];calwave=[];met={}
    for name in [*des,'cal']:
        legal=np.load(OUT/f'{name}_legal.npz')
        sealed=np.load(OUT/f'{name}_score.npz')
        noise.append(legal['y']-sealed['target'])
        pwr=np.sqrt(np.mean(abs(sealed['target']-legal['blank'])**2,axis=1))
        met[name]=dict(db_median_rms=db(np.median(pwr)),median_db=float(np.median(20*np.log10(pwr))))
        if name in des:
            dat=np.load(OUT/f'modes_{name}.npz')
            # Independent field-product implementation, component-wise without conjugation
            h=dat['H']
            u=np.stack([np.sum(h[:,:,:,i]*h[:,:,:,j],axis=2) for i,j in zip(*U)],axis=1)
            j=-Q/2*u.reshape(200,-1)
            vals=np.linalg.svd(np.vstack((j.real,j.imag))*.1*np.sqrt(125)/SIG,compute_uv=False)
            near(vals,dat['sv'],2e-7)
            assert int(sum(vals>=1))==int(next(v for v in diag if v['arm']==name and v['grid']=='main')['rank'])
            delta.append(rel(vals,dat['modal_sv']))
            q=all_s(legal['emptyZ'],des[name]['tune'])
            idx=perm(des[name]['active']);q=q[np.ix_(idx,idx)]
            z=loads(des[name]['off'],0)[:,4:]
            gamma=(z-50)/(z+50);L=gamma[:,:,None]*np.eye(8)
            full=q[None,:4,:4]+q[None,:4,4:]@la_block(L,q[4:,4:],q[4:,:4])
            near(upper(full),legal['blank'])
            near(full,dat['schur'],1e-7)
            counts[name]=int(sum(vals>=1))
        for tag in (tags(des[name]) if name in des else ['ball']):
            pr=np.load(OUT/(f'{name}_{tag}_pred.npz' if tag!='ball' else 'cal_pred.npz'))
            sc=[v for v in scores if v['arm']==name and v['method']==tag] if name!='cal' else records('cal_scores.csv')
            if waves and name in des: m=model(name,tag)
            for i,u in enumerate(pr['x']):
                g=geometry(u.reshape(5,5,5),a['fine'][i])
                for k in g:near(g[k],sc[i][k])
                f=holdout(sealed['held'][i],sealed['held_empty'],pr['held'][i]);near(f,sc[i]['held_rel'])
                assert np.min(u)>=-1e-10 and np.max(u)<=4+1e-10
                if waves and name in des:
                    z,_=material(*m,u)
                    replay.append(max(rel(upper(network(z,*oper(des[name]))[0]),pr['pred'][i]),rel(hold(z,des[name]),pr['held'][i])))
                valid+=1
            if tag in ['main','ball']:
                paired[name]=np.array([[float(r[k]) for k in ('rel','held_rel','IoU','inside','bg_rms')] for r in sc])
                if name!='cal':
                    s=next(v for v in summary if v['arm']==name and v['method']==tag)
                    near(np.median(paired[name],axis=0),[s[k] for k in ('rel','held_rel','IoU','inside','bg_rms')])
    for y in noise:near(y,noise[0])
    assert max(delta)<1e-7
    if waves: assert max(replay)<1e-9
    for fname,cols in [('robust_scores.csv',True),('finer_scores.csv',False)]:
        for row in records(fname):
            n=row['arm'];tag=row.get('tag','finer')
            idx=int(row['id'])-1
            sealed=np.load(OUT/f'{n}_score.npz')
            hh=np.load(OUT/f'{n}_grid8.npz')['held'] if tag in ('long8','finer') else sealed['held']
            pr=np.load(OUT/(f'robust_{n}_{tag}.npz' if cols else f'{n}_finer.npz'))
            near(holdout(hh[idx],sealed['held_empty'],pr['held'][idx]),row['held_rel'])
            near(geometry(pr['x'][idx].reshape((5 if cols else 6,)*3),a['fine'][idx])['rel'],row['rel'])
            valid+=1
    # Degenerate doublet and a nondegenerate spectator. Rank-one update leaves one vector exact.
    r=np.diag([2.,3.,4.]);x=r@np.diag([.4,.4,3.])
    b=np.array([1.,.5,-.25]);v=la.eigvalsh(x+1e-6*np.outer(b,b),r)
    split=(v[1]-.4)/1e-6
    near(v[0],.4);near(split,1/2+.25/3,2e-6)
    old=list(csv.DictReader((ROOT/'legacy/results/link_and_deletions.csv').open()))
    legacy=[v for v in old if v['anchor']=='development' and v['drop']=='none']
    assert [int(next(v for v in legacy if v['fixture']==n)['effective']) for n in ['near','closed_modal']]==[86,53]
    pec=json.loads((OUT/'pec_results.json').read_text())['results']
    assert max(row['transpose_rel'] for row in pec)<1e-12
    assert pec[-1]['far_rel']<.02
    from pec_check import mie
    aux=json.loads((OUT/'pec_auxiliary.json').read_text())
    assert len(aux)==7
    for row in aux:
        ar=np.load(OUT/f"pec_aux_{row['level']}_{round(100*row['ratio'])}.npz")
        ref=mie(ar['theta'])[0]
        far=[rel(v,ref) for v in ar['far']]
        np.testing.assert_allclose(far,row['far'],atol=1e-15,rtol=1e-7)
        if row['level']==3:assert max(far)<1e-12
        if row['level']==3 and row['ratio']==.31:assert max(row['independent'])<1e-12
    wins={}
    for n in ('mixed','cal'):
        diff=paired[n]-paired['closed']
        wins[n]=dict(lower_L2=int(sum(diff[:,0]<0)),lower_held=int(sum(diff[:,1]<0)),higher_IoU=int(sum(diff[:,2]>0)),
                     lower_inside=int(sum(diff[:,3]<0)),lower_bg=int(sum(diff[:,4]<0)),joint=int(sum((diff[:,0]<0)&(diff[:,1]<0))),
                     leave_one_out_median=[float(np.median(np.delete(diff[:,0],i))) for i in range(6)])
    out=dict(endpoints=valid,counted=counts,max_spectrum_relative=max(delta),paired=wins,
             signals=met,stop=Counter(q['status'] for q in fits),doublet_slope=split,
             noise_rms=rms(noise[0]),max_primary_wave_replay=max(replay) if waves else None,sec=time.perf_counter()-t)
    print(json.dumps(out,indent=2))
    if waves:dump(OUT/'verification.json',out)

def la_block(L,D,E):
    return np.linalg.solve(np.eye(8)[None]-L@D,L@E)
if __name__=='__main__':main('--waves' in sys.argv)
