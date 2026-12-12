"""Algebraic intervention in exactly the same six-mode truncated model."""
from prediction import *

def product_terms(arr,f,source,loads,cut=6):
    ids=arr['order'][:cut]
    E=arr['fields'][:,:cut].reshape(-1,3,cut)
    b=arr['coupling'][ids]
    lam=arr['lam'][ids]
    den=b/(1+1j*lam[:,None])
    right=np.broadcast_to(2*np.sqrt(50)*source,(len(loads),12,source.shape[1]))
    co=den[None]@np.linalg.solve(np.eye(12)+(loads-arr['source'][0])[:,:,None]*(b.T@den)[None],right)
    # Signs of the stored oriented modal fields cancel in the diagonal term.
    i,j=np.triu_indices(source.shape[1]);K=(E*E).sum(1)
    tab=np.stack([co[:,:,a]*co[:,:,b] for a,b in zip(i,j)],axis=1).reshape(-1,cut)
    return -(1j*np.pi*f/(3*rwg.ETA))*tab@K.T

def run():
    t=now()
    rows=[]
    for tag in ['originalB','fin']+sys.argv[1:]:
        fs=json.loads((DATA/f'{tag}_config.json').read_text())['fs']
        noise=d.SIG*np.sqrt(len(fs))
        results=[]
        for f in fs:
            arm=source_tag(tag,f)
            with np.load(DATA/f'{arm}_main_empty_{int(round(f*1000))}.npz') as data:
                JA=product_terms(data,f,d.PA,data['source'])
                JH=product_terms(data,f,d.PB,np.full((1,12),d.rest(f)))
                results.append((data['JA_6'],data['JH_6'],JA,JH))
        results.append(tuple(np.concatenate(vals) for vals in zip(*results)))
        for f,(JA,JH,AA,HH) in zip([*fs,'all'],results):
            x=compare(JA,JH,noise)[0]; y=compare(AA,HH,noise)[0]
            rows.append(dict(arm=tag,GHz=f,active=x['rA'],hidden=x['rB'],active_diag=y['rA'],
                             hidden_diag=y['rB'],active_diff=rel(AA,JA),hidden_diff=rel(HH,JH)))
    table('cross_terms.csv',rows);save('cross_cost.json',cost(t))
if __name__=='__main__':run()
