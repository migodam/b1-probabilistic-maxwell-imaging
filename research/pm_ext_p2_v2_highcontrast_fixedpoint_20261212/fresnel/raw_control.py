"""Check warm FFT-CIE-I's unmodified materials on PP only, after fitting."""
from campaign import *
def paired(t):
    root=OUT/'raw_check'/t
    if (root/'control_seal.json').exists():checkseal(root/'control_seal.json');return
    root.mkdir(parents=True,exist_ok=True)
    p=OUT/t/'FFT-CIE-I'
    checkseal(p/'fit_seal.json')
    receipt=json.loads((p/'receipt.json').read_text())
    completed=[e for e in receipt['history'] if e['n']==24 and e.get('eligible')]
    start=completed[0]
    trials=[e for e in completed if e['event']=='trial']
    steps={e['step']:e for e in trials[:1]+trials[-1:]}
    with np.load(p/'aux.npz') as z:aux=z['chi']
    with np.load(p/'sealed.npz') as z:actual=z['proposals']
    tic=clock();b=train(t,24,FIT_MHZ)
    sync();setup=clock()-tic
    results=[];saved={}
    for step,e in steps.items():
        x=cp.asarray(aux[step-1].ravel())
        post=cp.asarray(actual[e['id']].ravel())
        assert norm(post-prox(x,Settings().trial_prox))<1e-5
        original=states_audit(b,x,'sparse',Settings(),lambda:None,False)
        record=dict(target=t,step=step,initial=start['fit'],pre=original.info['fit'],post=e['fit'],
                  pre_nonzero=original.info['nonzero'],post_nonzero=e['nonzero'],
                  chi_relative_change=norm(post-x)/norm(x),pre_seconds=original.info['audit_seconds'],
                  post_seconds=e['audit_seconds'],setup=setup,max_res=original.info['resmax'])
        print(record,flush=True)
        saved['wave'+str(step)]=original.waves
        saved['res'+str(step)]=np.asarray(original.residuals)
        results.append(record)
    np.savez_compressed(root/'raw.npz',**saved)
    save_json(root/'control.json',results)
    seal(root,'control_seal',['raw.npz','control.json'])
if __name__=='__main__':
    inputs();all_sealed()
    for t in TARGETS:paired(t)
    zip_file('raw_check',[OUT/'raw_check'])
    print('raw checks complete')

