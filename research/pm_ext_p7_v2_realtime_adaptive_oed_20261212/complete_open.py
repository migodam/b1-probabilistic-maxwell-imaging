"""Training-only precision escalation. Preserve all original arrays, including failed fits."""
from study import *
from run_open import unique,digest
from io_utils import save
import refine,shutil,argparse,time,json
from concurrent.futures import ProcessPoolExecutor,as_completed

def jobs(ready_only=False,indices=None):
    from nofeedback import cases
    for a,b in {**unique(),**{a:a for a in cases()}}.items():
        if a!=b or (indices is not None and OBJECTS.index(a[0]) not in indices):continue
        name=key(*a)
        for root in ([W,W/'native'] if a[3]=='serial' else [W]):
            f=root/'pred'/(name+'.npz')
            af=root/'audit'/f.name
            if ready_only and not(f.exists() and af.exists()):continue
            assert f.exists() and af.exists() and str(load(af)['sha256'])==digest(f),name
            if (root/'pre_refine/pred'/f.name).exists():continue
            if refine.needed(load(f),load(af)):yield root,name

def carry(job):
    root,stem=job
    assert not (root/'seal.json').exists()
    out=root/'precision'
    f=root/'pred'/(stem+'.npz')
    old=load(f)
    item=out/'summary'/(stem+'.json')
    if item.exists():
        record=json.loads(item.read_text())
        assert str(load(out/'before_audit'/f.name)['sha256'])==digest(f)
    else:record=refine.run_case(root,out,stem,max_trials=80)
    if not record['passed']:
        from continue_precision import extend
        out,record=extend(root,stem,record)
    new=load(out/'pred'/f.name)
    if not record['passed']:
        return f"needs attention {stem} {record['stop']} {record['model_drop_bound']} {record['model_step']}"
    for field in ('input_held','input_codes','input_sigma','input_y'):
        assert np.array_equal(new[field],old[field])
    assert int(new['nfev'])>int(old['nfev'])
    assert digest(out/'pred'/f.name)==str(load(out/'audit'/f.name)['sha256'])
    for fld in ('pred','audit'):
        dest=root/'pre_refine'/fld/f.name
        dest.parent.mkdir(exist_ok=True,parents=True)
        assert not dest.exists()
        shutil.copyfile(root/fld/f.name,dest)
    for fld in ('pred','audit'):
        os.replace(out/fld/f.name,root/fld/f.name)
    return f"passed {root.name} {stem} steps {record['refine_trials']} cpu {record['refine_cpu_s']:.3f}"

def report():
    rows=[]
    for root in (W,W/'native',W/'wiring'):
        for f in sorted((root/'pre_refine/pred').glob('*.npz')):
            old=load(f);a=load(root/'pre_refine/audit'/f.name)
            v=load(root/'pred'/f.name);q=load(root/'audit'/f.name)
            rows.append(dict(group=('main' if root==W else root.name),session=f.stem,
                  before_converged=old['converged'],before_audit=a['converged'],before_stop=old['stop'],
                  before_nfev=old['nfev'],before_audit_s=a['wall_s'],before_audit_cpu_s=a['cpu_s'],
                  before_audit_mvp=a['mvp'],before_model_step=a['model_step'],
                  before_model_drop_bound=a['model_drop_bound'],before_kkt=a['kkt'],
                  after_model_step=q['model_step'],after_model_drop_bound=q['model_drop_bound'],after_kkt=q['kkt'],
                  refined_s=v['refine_setup_s']+v['refine_fit_s']+v['refine_predict_s'],
                  refined_cpu_s=v['refine_cpu_s'],trials=v['refine_trials'],accepted=v['refine_accepted'],
                  converged=bool(q['converged'] and v['converged'])))
    if rows:save(EV/'refinements.csv',rows)
    from continue_precision import tabulate
    segments=tabulate()
    print('Refinement certificates',len(rows),'extra rows',len(segments))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--jobs',type=int,default=2)
    ap.add_argument('--ready-only',action='store_true');ap.add_argument('--report',action='store_true')
    ap.add_argument('--indices',nargs='+',type=int)
    args=ap.parse_args()
    if not args.report:
        items=list(jobs(args.ready_only,args.indices))
        print('Eligible',len(items),time.ctime(),flush=True)
        failed=0
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            for f in as_completed([ex.submit(carry,j) for j in items]):
                outcome=f.result()
                failed+=int(outcome.startswith('needs'))
                print(outcome,flush=True)
        if failed:sys.exit('Not all endpoints passed')
    report()
