"""Post-continuation pre-score numerical cancellation check. The primary seal never changes."""
from common import *
from polish import completed_seal,final_path,free_indices,residual_hessian
from terminal import TOL,evaluate,kkt,quadratic,inf
from scipy.linalg import eigvalsh
def check(work,verification=completed_seal):
    sealed=verification(work)
    pub=read(work/'public.npz')
    t=perf_counter()
    out=work/'roundoff'
    out.mkdir(exist_ok=True)
    if (work/'roundoff_seal.json').exists():
        return verify_extra(work)
    report=dict(base=sealed['time'],contract=hashfile(HERE/'ROUNDOFF_ZH.md'),cases={},files={})
    model=hold=None
    for name in sealed['jobs']:
        with np.load(final_path(work,name),allow_pickle=False) as obj:
            parent=json.loads(str(obj['receipt']))
            if parent['fit_success']:continue
            x=obj['x']
        if model is None:
            model=build_model(CONFIG,pub)
            hold=Holdouts(CONFIG,read(work/'prediction_geometry.npz'))
        start=perf_counter();cpu=process_time()
        scan=read(work/'scans'/(name+'.npz'))
        state=Verified(model)
        gamma=pub['gamma'][scan['code_ids']]
        y=scan['train'];sigma=scan['sigma']
        def evaluate_at(v):return evaluate(state,v,pub['prior'],gamma,y,sigma)
        F,g,H,w,S,data=evaluate_at(x)
        ids=free_indices(x,g)
        Q=H[np.ix_(ids,ids)]+residual_hessian(model,x,ids,gamma,w-y,sigma)
        shift=max(.02-float(eigvalsh(Q,subset_by_index=[0,0],check_finite=False)[0]),0.)
        candidate=x.copy()
        candidate[ids]=quadratic(Q+shift*np.eye(len(Q)),g[ids],x[ids])[0]
        step=candidate-x
        F1,g1,_,w1,s1,data1=evaluate_at(candidate)
        slope=float(g@step)
        def integral(n):
            nodes,weights=np.polynomial.legendre.leggauss(n)
            return float(.5*sum(weight*(step@evaluate_at(x+.5*(a+1)*step)[1]) for a,weight in zip(nodes,weights)))
        d5=integral(5);d9=integral(9)
        ok=(inf(step)<=1e-6 and abs(F1-F)<=1e-10*F and kkt(candidate,g1)<=TOL<kkt(x,g)
            and slope<0 and max(d5,d9)<=.0001*slope and abs(d5-d9)<=.01*abs(d9))
        details=dict(success=bool(ok),KKT0=kkt(x,g),KKT1=kkt(candidate,g1),step_inf=inf(step),
                     initial_value=F,raw_value_difference=F1-F,start_slope=slope,integral5=d5,integral9=d9,
                     calls=state.calls,max_residual=state.max_residual,max_reciprocity=state.max_reciprocity)
        report['cases'][name]=details
        if ok:
            wall=perf_counter()-start;cost=process_time()-cpu
            st=perf_counter();cp=process_time()
            h1,h2=hold.waves(candidate.tobytes())
            pr=parent.copy()
            pr.update(fit_success=True,kkt=kkt(candidate,g1),stop='projected gradient with integrated decrease',
                      max_residual=max(parent['max_residual'],state.max_residual),
                      max_reciprocity=max(parent['max_reciprocity'],state.max_reciprocity),
                      max_sv=float(np.linalg.norm(s1,2)),objective=F1,objective_data_sse=data1,
                      fit_s=parent['fit_s']+wall,fit_cpu_s=parent['fit_cpu_s']+cost,
                      nfev=parent['nfev']+state.calls,predict_s=parent['predict_s']+perf_counter()-st,
                      predict_cpu_s=parent['predict_cpu_s']+process_time()-cp)
            path=out/(name+'.npz')
            write_npz(path,x=candidate,S=s1,pred=w1,h1=h1,h2=h2,gradient=g1,receipt=json.dumps(pr))
            report['files'][name]=hashfile(path)
        progress(details)
    report.update(time=now(),wall_s=perf_counter()-t)
    write_json(work/'roundoff_seal.json',report)
    return verify_extra(work)
def verify_extra(work):
    receipt=json.loads((work/'roundoff_seal.json').read_text())
    for name,hsh in receipt['files'].items():
        assert hashfile(work/'roundoff'/(name+'.npz'))==hsh
    return receipt
if __name__=='__main__':check(WORK if len(sys.argv)==1 else Path(sys.argv[1]))
