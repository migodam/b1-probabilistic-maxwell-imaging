"""Score only pre-existing locked paths, the locked one-step diagnostics and the new sealed pair."""
from a_paths import *
import time,resource
from numpy.linalg import norm
sys.path[:0]=[str(W/'input/source'),str(A),str(A/'source')]
import field
import score as ref
from objects3 import score,project
from functools import lru_cache
OUT=W/'run'
@lru_cache(None)
def data(i):return np.load(A/'data/offline'/f'Y{i:02d}.npz')['x'],dict(np.load(A/'data/offline'/f'yee_{i:02d}.npz'))
def cos(x,d):
    n=norm(x)*norm(d)
    return float(x@d/n) if n>0 else 'NA'
def grade(x,pred,i,b):
    y,z=data(i);s=score(x.reshape((8,)*3),y)
    h=ref.offline_signals(z,b,'cal',pred)
    w=int(h['H1']<.30 and h['H2']<.30);j=int(w and s['fine_iou']>.5 and s['fine_rel']<.5)
    return dict(**s,**h,joint=j,waves=w)
def qget(p):
    with np.load(p) as z:return dict(z)
def same():
    dest=W/'same';rows=[]
    for b in BANDS:
        assert len(list(dest.glob(b+'_*.npz')))==18
        for rec in read(dest/(b+'.csv')):
            i=int(rec['object'][1:]);y,_=data(i);a=qget(dest/f"{b}_{i}_{rec['point']}.npz")
            x=a['x'];d=project(y,8).ravel()-x;stem=rec['arm']+'_'+rec['loading']+'_'
            step=a[stem+'step'];s=score((x+step).reshape((8,)*3),y);base=score(x.reshape((8,)*3),y)
            rec.update(cos_grad=cos(-a[stem+'gradient'],d),cos_free=cos(a[stem+'free'],d),cos_clip=cos(a[stem+'clip'],d),cos_step=cos(step,d),
                native_L2_before=base['fine_rel'],native_L2_after=s['fine_rel'],delta_L2=s['fine_rel']-base['fine_rel'],
                native_IoU=s['fine_iou'],dynamic_drop=float(rec['dynamic_before'])-float(rec['dynamic_after']),
                physical_drop=float(rec['physical_before'])-float(rec['physical_after']),
                physical_tv_drop=float(rec['physical_tv_before'])-float(rec['physical_tv_after']))
            if rec['point']=='start' and rec['loading']=='native':
                k=name(b,(i-1)//3,'VPD' if rec['arm']=='dynamic' else 'Frozen')
                old=np.load(A/'data/fit'/(k+'.npz'))['states'][1,(i-1)%3]-x
                rec['archive_step_rel']=norm(old-step)/norm(old)
            rows.append(rec)
    save(D/'A_same_point.csv',rows)
    print('same rows',len(rows),'max errors',[(k,max(float(u[k]) for u in rows)) for k in ['residual_gap','eq13_defect','dynamic_fd4','refresh_fd4','dynamic_fd5','refresh_fd5','dynamic_fd6','refresh_fd6']])
    results=[]
    for b,j,l in itertools.product(BANDS,['start','Frozen','VPD'],['native','shared']):
        z=[u for u in rows if (u['band'],u['point'],u['loading'])==(b,j,l)]
        vec=lambda k:np.array([float(u[k]) for u in z]).reshape(6,2)
        rec=dict(band=b,point=j,loading=l)
        for k in ['cos_grad','cos_step','step_L2','delta_L2','native_L2_after','dynamic_drop','physical_drop','physical_tv_drop','tangent_gap']:
            x=vec(k);rec[k+'_dyn'],rec[k+'_refresh']=np.median(x,axis=0)
        for k in ['native_L2_after','physical_after','dynamic_after','physical_tv_after']:
            x=vec(k);rec[k+'_wins']=int(np.sum(x[:,0]<x[:,1]))
        results.append(rec)
        print(b,j,l,'L2',vec('native_L2_after').round(4).T.tolist(), 'dynamic wins',rec['dynamic_after_wins'])
    save(D/'A_same_summary.csv',results)
def pair():
    assert len(json.loads((OUT/'predictions.json').read_text()))==4
    result=[];traj=[];cost=[]
    for r,m in itertools.product(range(2),ctrl):
        nm=name('II',r,m);meta=json.loads((OUT/f'fit_{nm}.json').read_text())
        q=qget(OUT/f'fit_{nm}.npz');h=qget(OUT/f'pred_{nm}.npz')
        prefix=qget(OUT/f'prefix_{nm}.npz');assert h['error'].max()<=1e-7
        meta['last_submit_s']=float(q['clock'][-1,2])
        if meta['prefix_stop']=='steps':meta['first_over_s']='NA'
        cost.append(dict(batch=r,method=m,**meta,replay_s=float(h['wall']),train_error_max=q['error'].max(),held_error_max=h['error'].max()))
        for i in range(3):
            n=r*3+i+1;z,_=data(n);k=dict(object=f'Y{n:02d}',batch=r,method=m);tr=list(trail(q,i))
            list(trail(prefix,i))
            vals=[score(x.reshape(8,8,8),z)['fine_rel'] for x in q['states'][:,i]]
            for e in tr:
                a=e['row'];now=e['current'];ix=e['returned']
                traj.append(dict(**k,**e,forward=a+1,raw=q['raw'][a,i],raw_current=q['raw'][now,i],raw_return=q['raw'][ix,i],
                      dynamic=q['aux'][a,i],L2=vals[a],current_L2=vals[now],return_L2=vals[ix]))
            for j,limit in enumerate([meta['paid'],int(h['n']),len(tr)]):
                idx=int(h['idx'][j,i]);assert idx==tr[limit-1]['returned']
                x=h['x'][j,i];assert np.array_equal(x,q['states'][idx,i])
                pk=grade(x,h['T'][j,i],n,'II')
                result.append(dict(**k,budget=['45s','equal','full'][j],forward=limit,paid_s=q['clock'][limit-1,2],
                      stop=meta['prefix_stop'] if not j else ('steps' if limit==len(tr) else 'prefix'),returned=idx,
                      rejected=tr[limit-1]['rejections'],selected_rejected=int(tr[idx]['step'] and not tr[idx]['accepted']),
                      selected_stage=tr[idx]['stage'],raw=q['raw'][idx,i],last_L2=vals[tr[limit-1]['current']],**pk))
    save(D/'A_refresh.csv',result);save(D/'A_refresh_steps.csv',traj);save(D/'A_refresh_cost.csv',cost)
    for u in result:
        if u['budget']=='45s':print('A1c',*[u[k] for k in ['object','method','forward','rejected','returned','joint','waves','fine_rel','fine_iou','H1','H2']])
def compact(s):
    return {k:s[k] for k in ['fine_rel','fine_iou','fine_inside','fine_background','fine_volume','H1','H2','joint','waves']}
def archive():
    old={(s['band'],s['method'],s['object']):s for s in read(A/'tables/Y_results.csv')}
    anchor={(s['band'],s['method'],s['object']):s for s in read(A/'tables/Y_start_and_end.csv')}
    directions={(s['band'],s['method'],s['object'],float(s['delta'])):s for s in read(A/'tables/Y_directions.csv') if s['tone']=='-1'}
    steps=[];objects=[];checks=[];snapshots=[];timing=[]
    for b,r,m in itertools.product(BANDS,range(2),MAIN+['Reverse']):
        nm=name(b,r,m);file=A/'data/fit'/(nm+'.npz')
        q=qget(file);info=json.loads(file.with_suffix('.json').read_text());pred=qget(A/'data/replay'/file.name)
        field_cost={}
        if m!='Reverse':
            log=qget(OUT/('trace_'+file.name));lk=json.loads((OUT/('trace_'+file.stem+'.json')).read_text())
            field_cost={'audit_'+k:v for k,v in lk.items()}
        timing.append(dict(key=nm,source='archive',batch=r,method=m,band=b,**info,raw_calls=len(q['clock'])+int(m=='Frozen'),
             paid=int(np.sum(q['clock'][:,2]<=45)),stop=q['stop'][0],score_replay_s=float(pred['wall']),**field_cost))
        for i in range(3):
            obj=3*r+i+1;oid=f'Y{obj:02d}';k=dict(object=oid,band=b,method=m,batch=r);ix=int(q['idx'][i])
            final=grade(q['x'][i],pred['T'][i],obj,b);s=old[b,m,oid]
            tr=list(trail(q,i));raw=q['raw'][:,i]
            diff=max(abs(float(s[key])-val) for key,val in compact(final).items())
            assert diff<1e-12 and ix==int(s['selected'])
            info0=dict(**k,selected=ix,selected_rejected=int(tr[ix]['step']!=0 and not tr[ix]['accepted']),rejections=tr[-1]['rejections'],
                stop=q['stop'][i],stage=tr[ix]['stage'],step=tr[ix]['step'],raw=raw[ix],**final)
            if m=='Reverse':
                objects.append(info0);continue
            y,_=data(obj);proj=project(y,8).ravel()
            xx=q['states'][:,i]
            results=[grade(x,tt,obj,b) for x,tt in zip(xx,log['T'][:,i])]
            idx=tr[-1]['current']
            info0.update(last_L2=results[idx]['fine_rel'],last_raw=raw[idx],last_H1=results[idx]['H1'],last_H2=results[idx]['H2'],last_joint=results[idx]['joint'])
            recs=[]
            for e in tr:
                a=e['row'];prev=e['before'];now=e['current'];best=e['returned'];trial=e['step']>0
                d=proj-xx[prev];dx=xx[a]-xx[prev];accepted=xx[now]-xx[prev]
                def get(key):return log[key][a,i]
                pstep=get('step')
                cosacc=cos(accepted,d)
                reason='segment_start' if not trial else ('rejected' if not e['accepted'] else ('zero_update' if cosacc=='NA' else 'accepted'))
                assert abs(e['lambda_before']-get('damping'))<1e-9*max(1.,get('damping'))
                rec=dict(**k,**e,forward=a+1+int(m=='Frozen'),delta=0 if m=='DBIM' else (12.,5.4,2.16,.756,.18,0.)[e['stage']-1],
                    aux=q['aux'][a,i],raw=raw[a],raw_current=raw[now],raw_return=raw[best],cos_gradient=cos(-get('gradient'),d),
                    cos_LM=cos(get('free'),d) if trial else 'NA',cos_clipped=cos(get('projected'),d) if trial else 'NA',
                    cos_trial=cos(dx,d),cos_accepted=cosacc,reason=reason,
                    step_LM=norm(get('free')) if trial else 'NA',step_clipped=norm(get('projected')) if trial else 'NA',
                    step_trial=norm(dx),step_accepted=norm(accepted),reg=get('reg'),step_scale=get('scale') if trial else 'NA',
                    proposal=('active' if get('used') else 'diagonal') if trial else 'none',active_fraction=get('active') if trial else 'NA',
                    box_fraction=np.mean((xx[now]<=0.)|(xx[now]>=12.)),L2_change=results[now]['fine_rel']-results[prev]['fine_rel'],
                    trial_change=results[a]['fine_rel']-results[prev]['fine_rel'],physical_change=raw[now]-raw[prev],
                    proposed_step_replay_abs=norm(pstep-dx) if trial else 'NA',proposed_step_replay_rel=norm(pstep-dx)/norm(dx) if trial and norm(dx)>0 else 'NA',
                    **{prefix+'_'+key:v for prefix,index in [('trial',a),('current',now),('return',best)] for key,v in compact(results[index]).items()})
                steps.append(rec);recs.append(rec)
                labs=[]
                if a==0:labs.append('start')
                if e['first']:labs.append('first_nonzero')
                if trial and e['trial'] in (5,10):labs.append('trial_'+str(e['trial']))
                if a==len(tr)-1 or tr[a+1]['stage']!=e['stage']:labs.append('end_'+str(e['stage']))
                if a==ix:labs.append('selected')
                snapshots.extend([dict(event=l,**rec) for l in labs])
            initial=recs[0]['cos_gradient'];delta=0 if m=='DBIM' else 12
            c_old=float(anchor[b,m,oid]['initial_cosine'])
            assert abs(c_old-float(directions[b,'Frozen' if m=='Frozen' else 'VPD',oid,delta]['cosine']))<1.e-10
            fi=next((u for u in recs if u['first']),recs[0])
            info0.update(cos_initial=initial,first_trial=fi['trial'],cos_first_LM=fi['cos_LM'],cos_first_accepted=fi['cos_accepted'],
                         first_norm=fi['step_accepted'],first_L2=fi['current_fine_rel'],first_stage_L2=recs[10]['current_fine_rel'])
            objects.append(info0)
            u=np.array([v['proposed_step_replay_abs'] for v in recs if v['step']])
            checks.append(dict(**k,cos_archive=c_old,cos_replay=initial,cos_abs_error=abs(initial-c_old),archive_score_gap=diff,
                raw_max_abs=max(abs(raw-log['raw'][:,i])),aux_max_abs=max(abs(q['aux'][:,i]-log['aux'][:,i])),
                field_error_max=log['field_error'][:,i].max(),held_gap_rel=norm(log['T'][ix,i]-pred['T'][i])/norm(pred['T'][i]),
                step_abs_max=u.max(),step_abs_median=np.median(u),step_gt1e_3=int(sum(u>1e-3)),
                equal_best=1,equal_idx=1,equal_x=1))
    save(D/'A_steps.csv',steps);save(D/'A_events.csv',snapshots);save(D/'A_endpoints.csv',objects)
    save(D/'A_replay_checks.csv',checks);save(D/'A_cost.csv',timing)
    paired=[]
    for b,i,other in itertools.product(BANDS,range(1,7),['DBIM','Frozen','Reverse']):
        lookup={s['method']:s for s in objects if s['band']==b and s['object']==f'Y{i:02d}'}
        a=lookup['VPD'];v=lookup[other]
        paired.append(dict(band=b,object=a['object'],VPD_minus=other,**{k:a[k]-v[k] for k in compact(a)},
                           **({k:a[k]-v[k] for k in ['first_L2','last_L2','first_norm','cos_initial']} if other!='Reverse' else {})))
    save(D/'A_paired.csv',paired)
    for b,m in itertools.product(BANDS,MAIN+['Reverse']):
        s=[z for z in objects if (z['band'],z['method'])==(b,m)]
        print('final',b,m,*[sum(z[k] for z in s) for k in ['waves','joint']],*[round(np.median([z[k] for z in s]),5) for k in ['fine_rel','H1','H2']])
    print('checks',[(k,max(y[k] for y in checks)) for k in ['cos_abs_error','raw_max_abs','aux_max_abs','field_error_max','held_gap_rel','step_abs_max']])
if __name__=='__main__':
    for mode in sys.argv[1:] or ['same','pair','archive']:
        st=time.perf_counter()
        globals()[mode]()
        print('score',mode,'seconds',time.perf_counter()-st,'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
