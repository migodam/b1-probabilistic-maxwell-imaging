"""Group-level timings for this round. Each fit batch or calibration is charged once."""
from summarize_new import *
from collections import Counter
def make():
    out=[]
    for label in ['primary','currents','phase','smallshift','bands']:
        path=D/('smallshift' if label=='smallshift' else '')
        part='phase' if label=='smallshift' else label
        rows=rd(path/('grade_'+part)/'timing.csv')
        groups={}
        for r in rows:
            meta=json.loads((path/('fit_'+part)/('b%02d_%s.json'%(int(r['batch']),r['method']))).read_text())
            groups[tuple(meta['setup_group'])]=meta['setup']
        out.append(dict(track=label,device=rows[0]['device'],batches=len(rows),cap=rows[0]['cap'],
            setup=sum(groups.values()),wall=arr(rows,'wall').sum(),write=arr(rows,'io').sum(),
            replay=arr(rows,'replay_wall').sum(),stops=str(dict(Counter(r['stop'] for r in rows))),
            beyond=arr(rows,'excess').sum(),max_err=arr(rows,'max_err').max(),peak_MB=arr(rows,'peak_mb').max()))
    for n in [8,12,16]:
        p=D/'std'/('fit%d'%n)
        meta=json.loads((p/'machine.json').read_text())
        rr=sel(rd(E/'resolution.csv'),n=n)
        q=list({(r['method'],(int(r['key'][1:])-1)//int(r['batch'])):r for r in rr}.values())
        assert len(q)==(6 if n==8 else 4)
        out.append(dict(track='standard%d'%n,device=meta['device'],batches=len(q),
            cap=q[0]['cap'],setup=meta['setup'],wall=arr(q,'wall').sum(),
            stops=str(dict(Counter(r['stop'] for r in q))),max_err=arr(rr,'max_err').max()))
    meta=json.loads((D/'switched'/'machine.json').read_text())
    rr=rd(E/'switched.csv')
    q=list({(r['batch'],r['layout']):r for r in rr}.values())
    out.append(dict(track='switched',device=meta['device'],batches=len(q),cap=45,setup=meta['setup'],
         wall=arr(q,'wall').sum(),stops=str(dict(Counter(r['stop'] for r in q))),max_err=arr(rr,'error').max()))
    write('costs',out)
    diag=[]
    for i in range(1,9):
        with np.load(D/'truth_bands'/('g%d.npz'%i)) as a:
            logs=a['log']
            diag.append(dict(obj=i,tones=len(logs),wall=float(a['wall']),max_error=logs[:,1].max(),
                   reciprocity=logs[:,2].max(),nnz=(a['x']>0).sum()))
    write('acquisition',diag)
    meta=json.loads((D/'balls'/'runtime.json').read_text())
    write('other_time',[dict(track=key,wall=s) for key,s in [
       ('balls24_all',meta['total']),('polish_extra',sum({r['band']:float(r['wall_all']) for r in rd(E/'polish.csv')}.values())),
       ('yee9',arr(rd(E/'yee.csv'),'wall').sum()),('std_capture',sum({r['key']:float(r['acq']) for r in sel(rd(E/'resolution.csv'),n=8)}.values()))]])

    # The analytic noise argument assumes an exact calibrated empty response.
    # Check the actual bound also with finite numerical empty-cavity mismatch.
    sys.path.insert(0,str(Z.parent))
    from field import ZERO,GAIN,M
    audit=[]
    for tag in ('primary','bands'):
        keys=rd(E/(tag+'_direction.csv'))
        for r in sel(rd(E/(tag+'.csv')),method='VPD'):
            b,j,i=map(int,[r['batch'],r['row'],r['obj']])
            if tag=='primary':
                truth=A/'primary'/('i%d_q300_e%s.npz'%(i,r['eps']))
                obs=A/'obs_primary'/('b%02d_F16.npz'%b)
            else:
                truth=D/'truth_bands'/('g%d.npz'%i)
                obs=D/'obs_bands'/('b%02d.npz'%b)
            with np.load(truth) as file:
                ix=slice(0,6) if tag=='primary' else file['band_ix'][int(r['band'])-1,:-1]
                true=file['T'][ix,:M,:M];bg=file['T0'][ix,:M,:M]
            U=(np.load(obs)['S'][j]-ZERO*np.eye(M))/GAIN
            error=np.linalg.norm(U-true)
            max_f=np.linalg.norm(((U+U.transpose(0,2,1))/2)-true,axis=(1,2)).max()
            eps=float(sel(keys,oid=r['oid'])[0]['noise_bound'])
            assert max_f<=eps
            audit.append(dict(oid=r['oid'],noise=error,nu=error/np.linalg.norm(true-bg),eps=eps,
                         max_projected=max_f,ratio=max_f/eps))
    write('noise_bound',audit)
if __name__=='__main__':make()
