"""Crossed fine meshes and locked commands. This is a diagnostic, echo matching is not imposed."""
from pb_ops import *
def audit(tag):
    t0=stat();rows=[]
    for n,s in product(LABEL, ('locked_plan','F18_common','F22_common','F18_balanced','F22_balanced')):
        p=OUT/'ranks'/('check_'+tag+'_'+n+'_'+s+'.npz')
        if s==tag+'_common':p=rankpath('J'+tag[1:],n)
        if s==name(tag):p=rankpath(tag,n)
        sv(p,tag,n,s)
        x=load(p)
        if p.stem.startswith('check_') and 'A' in x:save(p,**{k:v for k,v in x.items() if k not in ('A','B')})
        e=[]
        for f in TONES:
            c,w=schedule(s,n,f)
            ref=targets()[f] if s=='locked_plan' else np.array(json.loads((OUT/(s+'.json')).read_text())[str(f)]['target'])
            e.extend(w@powers(field(tag,n,f),f,c)/20/ref-1)
        for m,t in product(MODES,TAUS):
            a,b,c=summary(x[m],t)
            rows.append(dict(tag=tag,layout=n,plan=s,matched=int(s.startswith(tag)),tau=t,assembly=m,count=a,
                odd=summary(x[m+'_odd'],t)[0],last=b,after=c,max_rel_echo_error=max(abs(np.array(e))),
                **{f'error_{f}_{what}':v for (f,what),v in zip(product(TONES,['first','ball16']),e)}))
    return rows,dict(tag=tag,**cost(t0))
if __name__=='__main__':
    from multiprocessing import get_context
    with get_context('spawn').Pool(2) as pool:out=pool.map(audit,['F18','F22'])
    write('E1_crossed_plans.csv',[row for a,b in out for row in a])
    write('E1_crossed_cost.csv',[b for a,b in out])
