"""Offline paired 2×2 diagnosis. Both the original and additional seals must exist."""
from run import *
from grade import sealed,protected,holdout_metrics,material_metrics,chi2
from verify import repeat,means,triangle,rm,penalty
from readback import vectors
from statistics import median
from collections import Counter
def endpoints():
    receipt=read_json(SUB/'seal.json')
    assert receipt['prediction_seal'] and receipt['ids']==OBJECTS and len(receipt['rows'])==ND
    meta,p,m=sealed()
    history=read_json(BASE/'summary.json')
    assert history['score_epoch_s']<receipt['material_epoch_s']<receipt['bare_epoch_s']<receipt['forecast_epoch_s']
    x=read_npz(SUB/'predictions.npz');u=read_npz(SUB/'materials.npz')
    b=read_npz(SUB/'bare.npz')
    for z in (x,u,b):assert list(z['ids'])==OBJECTS
    assert np.array_equal(x['gamma'],p['gamma']) and np.array_equal(x['h2_code'],p['h2_code'])
    return receipt,meta,p,m,x,u,b
def verify_and_score():
    tick=clock()
    rec,meta,p,m,x,u,b=endpoints()
    references=protected()
    inputs=vectors()
    scores={(r['object_id'],r['arm']):r for r in csv_rows('scores.csv')}
    n=meta['arms'].index('N')
    a=ACTIVE[4];pas=passive_indices(12,a)
    total=Counter();gaps={}
    def close(k,v,w,tol=1.e-9):
        err=float(np.max(abs(np.asarray(v)-np.asarray(w))))
        assert np.allclose(v,w,rtol=1.e-11,atol=tol),(k,err)
        gaps[k]=max(gaps.get(k,0.),err)
    scored=[];epochs=[]
    sigma0=sigma()
    sigma6=np.hypot(sigma0,contract()['conditions'][KEY]['model_sigma'])
    cell=float(np.prod(np.diff(u['axes'],axis=1)[:,0]))
    for i,obj in enumerate(OBJECTS):
        row=rec['rows'][i]
        assert row['object_id']==obj and row['arm']=='L' and not row['white']
        assert row['source']=='D' and row['penalty']==8. and row['amplitude']==1.
        orig=read_npz(OUTPUT/f'{obj}_C0.npz')
        same=read_npz(OUTPUT/f'{obj}_D.npz')
        tmp=read_npz(SUB/f'{obj}_L.npz')
        trace,qps,details,info=json.loads(str(tmp['trace_json']))
        for k in ('x','m0','u0','x0','y0','open0','probes6'):
            assert np.array_equal(tmp[k],orig[k]),(obj,k)
        assert np.array_equal(tmp['guide'],same['guide'])
        assert np.array_equal(tmp['raw_guide'],same['raw_guide'])
        for k in ('probes12','waves'):assert np.array_equal(tmp[k][:len(orig[k])],orig[k])
        assert np.array_equal(x['u'][i].ravel(),tmp['u']) and np.array_equal(x['x'][i].ravel(),tmp['x'])
        assert np.array_equal(tmp['y'],u['fit'][i]) and np.array_equal(tmp['u'],u['u'][i])
        assert np.array_equal(x['x'][i],p['x'][i,n])
        observed,gamma,code=inputs[i]
        close('open',load(tmp['open_final'],a,gamma)[0],tmp['y'])
        dimensions=Counter()
        last=prev=None
        for j,probe in enumerate(trace):
            size=probe['n'];stage=probe['stage']
            v=tmp['probes'+str(size)][dimensions[size]]
            dimensions[size]+=1
            total['probes']+=1
            assert np.min(v)>=0. and np.max(v)<=4.
            assert probe['pde']<=1e-7 and probe['sv']<=1+1e-8
            close('raw',probe['sse'],np.linalg.norm(tmp['waves'][j]-triangle(observed))**2/(sigma6 if size==6 else sigma0)**2,1.e-7)
            if stage in ('start','transfer'):
                if stage=='transfer':close('transfer',v,repeat(last))
                ok=not probe['late']
            else:
                if stage=='mean':
                    old=penalty(last if size==6 else means(last))
                    new=penalty(v if size==6 else means(v))
                else:
                    assert stage=='details'
                    close('means',means(v),tmp['m0'])
                    old=8.*np.linalg.norm(last-tmp['guide'])**2
                    new=8.*np.linalg.norm(v-tmp['guide'])**2
                    total['detail_probes']+=1
                close('before',probe['before'],prev['sse']+old,1.e-7)
                close('after',probe['after'],probe['sse']+new,1.e-7)
                ok=not probe['late'] and probe['sse']<prev['sse'] and probe['after']<probe['before']
            assert ok==probe['accepted'] and probe['late']==(probe['charged_s']>180.)
            if ok:last=v;prev=probe
        assert np.array_equal(last,tmp['u']) and prev['charged_s']==row['selected_s']
        for q in qps:
            assert q.get('kkt',0.)<=1e-5 and q.get('mass_error',0.)<1.e-9 and q.get('kkt_rel',0.)<=1.e-8
            total['qps']+=1
        first=b['s1'][i][np.ix_([12,13],a)]
        aa,ap,pa,pp=[b['s2'][i][np.ix_(left,right)] for left,right in ((a,a),(a,pas),(pas,a),(pas,pas))]
        other=np.stack([aa+(ap*g)@np.linalg.solve(np.eye(8)-pp*g,pa) for g in x['gamma'][i]])
        close('h1_readout',first,x['h1'][i],1.e-11)
        close('h2_readout',other,x['h2'][i],1.e-11)
        close('charged',row['charged_s'],row['fit_solver_s']+row['bare_s']+row['code_s']+rec['setup_s']+rec['design_s'])
        assert row['eligible']==(row['charged_s']<=210 and row['selected_s']<=180 and row['kkt_detail']<=1.e-5 and row['mean_error']<1e-9)
        r=dict(**row)
        r.update(material_metrics(x['x'][i],references['truth'][i],cell))
        r.update({'fine_'+k:v for k,v in material_metrics(x['u'][i],references['truth_fine'][i],cell/8).items()})
        slot={**references,'h2_empty':references['h2_empty'][i]}
        for label in ('h1','h2'):
            y=x[label][i];pick=triangle if label=='h2' else np.asarray
            r.update(holdout_metrics(label,y,slot,i,triangle=label=='h2'))
            scale=np.sqrt(2.)*HOLDOUT_SIGMA
            r[label]=r[label+'_noisy_rms']/scale
            r[label+'_clean']=r[label+'_clean_rms']/scale
            r[label+'_relative']=r[label+'_noisy_rms']/rms(pick(references[label+'_raw'][i]-slot[label+'_empty']))
            length=pick(y).size
            r[label+'_limit']=float(np.sqrt(chi2.ppf(.995,2*length)/(2*length)))
            r[label+'_pass']=bool(r[label]<=r[label+'_limit'])
            close(label,r[label],rm(pick((first if label=='h1' else other)-references[label+'_raw'][i]))/scale)
        scores[obj,'L']=r;scored.append(r)
    save_csv(FOLDER/'scores.csv',scored)
    contrasts=[('L','C0'),('N','C0'),('D','C0'),('B','C0'),('N','L'),('B','D'),('D','L'),('B','N')]
    metrics='fine_rel_l2 fine_iou rel_l2 iou fine_inside_rel_l2 fine_bg_rms fine_volume_ratio h1 h2 h1_clean h2_clean original_sse charged_s'.split()
    pairs=[];interaction=[];summary={}
    for i,o in enumerate(OBJECTS):
        mat=lambda k:x['u'][i] if k=='L' else p['u'][i,meta['arms'].index(k)]
        eligible=lambda k:str(scores[o,k]['eligible'])=='True'
        comparisons={}
        for left,right in contrasts:
            tag=left+'-'+right
            delta={k:float(scores[o,left][k])-float(scores[o,right][k]) for k in metrics}
            comparisons[tag]=delta
            gap=np.linalg.norm(mat(left)-mat(right))
            valid=eligible(left) and eligible(right) and gap>1.e-10
            dual=valid and delta['h1']<0. and delta['h2']<0.
            shape=all(delta[k+'rel_l2']<=0 and delta[k+'iou']>=0 for k in ('','fine_'))
            pairs.append(dict(object_id=o,panel=group(i),contrast=tag,distance=gap,eligible=valid,
                         dual=bool(dual),shape=shape,all_six=bool(dual and shape),**delta))
        effects={}
        for k in metrics:
            d=lambda tag:comparisons[tag][k]
            effects[k]=d('B-D')-d('N-L')
            close('interaction',effects[k],d('B-N')-d('D-L'))
        interaction.append(dict(object_id=o,panel=group(i),**effects))
    for panel in ('replay','new'):
        block=summary[panel]={}
        for tag in [a+'-'+b for a,b in contrasts]+['interaction']:
            records=interaction if tag=='interaction' else [v for v in pairs if v['contrast']==tag]
            part=[v for v in records if v['panel']==panel];assert len(part)==6
            block[tag]={'medians':{k:float(median(r[k] for r in part)) for k in metrics}}
            if tag!='interaction':
                block[tag].update({k:sum(int(r[k]) for r in part) for k in ('dual','shape','all_six')})
                block[tag].update({k+'_wins':sum(int(r[k]>0 if k=='fine_iou' else r[k]<0) for r in part) for k in ('h1','h2','fine_rel_l2','fine_iou')})
                block[tag]['pass_ids']=[r['object_id'] for r in part if r['all_six']]
        block['L']={k:float(median(r[k] for r in scored if r['panel']==panel)) for k in metrics}
    save_csv(FOLDER/'contrasts.csv',pairs)
    save_csv(FOLDER/'interaction.csv',interaction)
    summary.update(at_epoch_s=epoch(),elapsed_s=clock()-tick,totals=dict(total),max_gap=gaps,stops=dict(Counter(r['stop'] for r in scored)))
    write_json(FOLDER/'summary.json',as_json(summary))
    for panel in ('replay','new'):
        for tag in ('L-C0','N-L','B-D','D-L','interaction'):print(panel,tag,summary[panel][tag])
if __name__=='__main__':
    with threadpool_limits(limits=1):verify_and_score()
