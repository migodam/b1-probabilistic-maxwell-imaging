"""Second and subsequent blocks only for training endpoints missing the first 80-step certificate."""
from study import *
from run_open import digest
from io_utils import save
import refine,converge,json
def extend(root,stem,first):
    filename=stem+'.npz'
    folder=root/'precision'
    old=load(folder/'pred'/filename)
    train=load(root/'legal'/filename)
    args=(train['codes'],train['y'],train['sigma'],load(SOURCE/'legal/design.npz')['codes'])
    for i in range(2,9):
        a=load(folder/'audit'/filename)
        assert digest(folder/'pred'/filename)==str(a['sha256']) and refine.needed(old,a)
        folder=root/'extensions'/str(i)
        p,q=folder/'pred'/filename,folder/'audit'/filename
        if p.exists():
            new=load(p)
            assert str(new['previous_material'])==str(a['sha256'])
        else:
            new=refine.refine(*args,old,max_trials=80)
            new['previous_material']=str(a['sha256'])
            new['precision_block']=i
            new['extra_wall_audit']=float(old.get('extra_wall_audit',0))+a['wall_s']
            new['extra_cpu_audit']=float(old.get('extra_cpu_audit',0))+a['cpu_s']
            new['extra_mvp_audit']=int(old.get('extra_mvp_audit',0))+a['mvp']
            new['last_block_trials']=new['refine_trials']
            new['last_block_cpu_s']=new['refine_cpu_s']
            new['last_block_fit_s']=new['refine_fit_s']
            for name in ('setup_s','fit_s','predict_s','cpu_s','fit_cpu_s','setup_cpu_s','predict_cpu_s',
                         'fit_mvp','predict_mvp','fit_rhs','predict_rhs','fit_batches','predict_batches',
                         'trials','accepted','corrector_rhs'):
                new['refine_'+name]+=old['refine_'+name]
            new['refine_history']=np.vstack([old['refine_history'],new['refine_history']])
            new['refine_max_resid']=max(old['refine_max_resid'],new['refine_max_resid'])
            write_npz(p,**new)
        if not q.exists():
            verify=converge.audit(*args,new)
            write_npz(q,sha256=digest(p),**verify)
        test=load(q)
        assert digest(p)==str(test['sha256'])
        passed=not refine.needed(new,test)
        improvement=(float(old['objective'])-float(new['objective']))/float(old['objective'])
        print(stem,'precision block',i,'trials',int(new['last_block_trials']),'drop',improvement,'certified',passed,flush=True)
        if passed or improvement<1.e-10 or i==8:
            row={k:np.asarray(new[k]).item() for k in ('refine_trials','refine_cpu_s','stop','model_step','model_drop_bound')}
            row.update(passed=passed)
            return folder,row
        old=new
    raise AssertionError
def tabulate():
    rows=[]
    for label,root in [('main',W),('native',W/'native')]:
        for item in sorted((root/'precision/summary').glob('*.json')):
            d=json.loads(item.read_text())
            if d['passed']:continue
            fn=item.stem+'.npz'
            for i,base in enumerate([root/'precision']+[root/'extensions'/str(j) for j in range(2,9)],1):
                f=base/'pred'/fn
                if not f.exists():
                    f=root/'pred'/fn
                    if int(load(f).get('precision_block',0))!=i:break
                    base=root
                u=load(f);v=load(base/'audit'/fn)
                assert digest(f)==str(v['sha256'])
                rows.append(dict(group=label,session=item.stem,precision_block=i,nfev=u['nfev'],
                    trials=int(u.get('last_block_trials',u['refine_trials'])),stop=u['stop'].item(),
                    objective=u['objective'],kkt=v['kkt'],step=v['model_step'],drop=v['model_drop_bound'],
                    passed=not refine.needed(u,v),cpu_s=u.get('last_block_cpu_s',u['refine_cpu_s']),
                    step_wall_s=u.get('last_block_fit_s',u['refine_fit_s']),audit_wall_s=v['wall_s'],audit_cpu_s=v['cpu_s']))
                if rows[-1]['passed']:break
    if rows:save(EV/'extra_segments.csv',rows)
    return rows
