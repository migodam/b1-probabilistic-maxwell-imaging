"""Independent audit of fit decisions, primitive wave arithmetic and output conservation."""
from common import *
from design import HOLDOUT_SIGMA

def run():
    t,c=clock(),cpu()
    seal=read_json(OUT/'seal.json')
    assert seal['prediction_seal'] and len(seal['rows'])==NPOINTS
    summary=read_json(HERE/'summary.json')
    assert summary['score_at_epoch_s']>=seal['forecast_at_epoch_s']
    def take(path,*keys):
        with np.load(path,allow_pickle=False) as f:return [f[k] for k in keys]
    x,u,h1,h2,nominal=take(OUT/'predictions.npz','x','u','h1','h2','gamma')
    s1,s2=take(OUT/'bare.npz','s1','s2')
    raw=take(DATA/'legal.npz',KEY+'_raw')[0]
    truth,fine,y1,y2=take(DATA/'sealed.npz','truth','truth_fine','h1_raw','h2_raw')
    with (HERE/'scores.csv').open() as f:rows=list(csv.DictReader(f))
    assert [(r['object_id'],r['arm']) for r in rows]==[(o,a) for i,o in enumerate(IDS) for a in SCHEDULE[i]]
    def triu(z):
        a,b=np.triu_indices(z.shape[-1])
        return z[...,a,b]
    def rms0(z):return float(np.linalg.norm(z)/np.sqrt(z.size))
    metrics={};states=audited=late=hits=0;dev=bound=0.;norm=0.
    minshift=1.e30
    for r in rows:
        obj,arm=r['object_id'],r['arm']
        i,j=IDS.index(obj),ARMS.index(arm)
        def check(k,val):
            dif=abs(float(r[k])-val)
            metrics[k]=max(float(dif),metrics.get(k,0.))
            assert np.isclose(float(r[k]),val,atol=1e-10,rtol=1e-11),(obj,arm,k,dif)
        a,b,w,tr,ca,fa=take(OUT/f'{obj}_{arm}.npz','x','u','y','trace_json','coarse_probes','fine_probes')
        trace,qp,cost,guide=json.loads(str(tr))
        assert np.array_equal(a.reshape((6,)*3),x[i,j]) and np.array_equal(b.reshape((12,)*3),u[i,j])
        if arm!='C0':assert np.array_equal(x[i,j],x[i,0])
        assert len(trace)==len(ca)+len(fa)
        hit=0;acc=0
        selected=None
        for v in trace:
            n=v['n'];mat=ca[hit] if n==6 else fa[acc]
            if n==6:hit+=1
            else:acc+=1
            states+=1
            late+=int(v['late'])
            assert v['late']==(v['charged_s']>180.)
            assert np.min(mat)>=0 and np.max(mat)<=4.
            assert v['pde']<=1e-7 and v['sv']<=1.+1e-8
            if v['stage'] in ('start','transfer'):
                assert v['accepted'] and not v['late']
                selected=(mat,v)
            else:
                expected=not v['late'] and v['sse']<selected[1]['sse'] and v['after']<v['before']
                assert expected==v['accepted']
                if expected:selected=(mat,v)
            if v['stage']=='details':
                m=mat.reshape(6,2,6,2,6,2).mean((1,3,5))
                dev=max(dev,float(abs(m.ravel()-a).max()))
                audited+=1
        assert np.array_equal(selected[0],b) and selected[1]['charged_s']<=180.
        assert dev<1e-9
        for k in qp:
            if k['stage']=='details':
                bound=max(bound,k['kkt'])
                assert k['mass_error']<1e-9
            else:assert k['kkt_rel']<=1e-8
        if arm=='B':
            assert guide['parameters']==3745 and guide['steps']==64 and guide['seed']==5121264
            minshift=min(minshift,float(np.linalg.norm(u[i,j]-u[i,0])))
        check('fit_rms',rms0(triu(w-raw[i])))
        check('fit_sse',np.linalg.norm(triu(w-raw[i]))**2/(contract()['conditions'][KEY]['thermal_sigma']**2))
        for pre,pred,gt in [('',x[i,j],truth[i]),('fine_',u[i,j],fine[i])]:
            inside=gt>=.35
            filled=pred>=.35
            check(pre+'rel_l2',np.linalg.norm(pred-gt)/np.linalg.norm(gt))
            check(pre+'iou',np.count_nonzero(inside&filled)/max(np.count_nonzero(inside|filled),1))
            check(pre+'inside_rel_l2',np.linalg.norm((pred-gt)[inside])/np.linalg.norm(gt[inside]))
            check(pre+'bg_rms',rms0(pred[~inside]))
        # Reverse the order of the two Schur factors in the H2 readout.
        act=ACTIVE[4];pas=np.setdiff1d(np.arange(12),act)
        b1=s1[i,j][np.ix_([12,13],act)]
        AA,AP,PA,PP=[s2[i,j][np.ix_(p,q)] for p,q in ((act,act),(act,pas),(pas,act),(pas,pas))]
        b2=np.stack([AA+(AP*g)@np.linalg.solve(np.eye(8)-PP*g,PA) for g in nominal])
        norm=max(norm,float(abs(b2-h2[i,j]).max()))
        assert np.array_equal(b1,h1[i,j]) and norm<1e-11
        for g,err in [('h1',b1-y1[i]),('h2',triu(b2-y2[i]))]:
            check(g+'_noisy_rms_over_sigma',rms0(err)/(2.**.5*HOLDOUT_SIGMA))
        check('charged_s',float(r['fit_solver_s'])+float(r['bare_s'])+float(r['code_s'])+
              seal['fit_setup_s']+seal['readout_setup_s']+seal['design_s'])
        assert (r['eligible']=='True')==(float(r['charged_s'])<=210.)
        hits+=1
    rep=as_json(dict(count=hits,states=states,detail_probes=audited,late=late,max_probe_mean_error=dev,
                  max_detail_kkt=bound,h2_algebra_gap=norm,min_network_movement=minshift,
                  max_abs=metrics,wall_s=clock()-t,cpu_s=cpu()-c,at_epoch_s=epoch()))
    write_json(HERE/'verification.json',rep)
    print(rep)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
