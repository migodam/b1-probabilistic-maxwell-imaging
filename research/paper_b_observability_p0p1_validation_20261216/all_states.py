"""Re-evaluate the selected trace bounds without a compressed QR or a code optimizer.
Collapse proof mixtures into a single Hermitian form, then independently scan all codes.
"""
from study import *
from spectra import STORE,jb,fieldpath,inputs
def kernel(folder,row,W):
    met=row['method']
    if met=='mixture':
        D=np.load(folder/'mixture.npz')['D']
        D=(D+1.e-10*np.eye(512))/(1+2.e-10)
        return (W-W@D)@W.conj().T
    if met=='projector':
        lam={'known':-1,'removed':0,'soft':3}[row['assembly']]
        bundle=np.load(folder/f'ridge_{lam}.npz')
        blocks=[(bundle['X'],bundle['P'],1.)]
    else:
        q=np.load(folder/('dual_path_long.npz' if met.endswith('long') else 'dual_path.npz'))
        weights=np.arange(1,len(q['ranks'])+1,dtype=float);weights/=weights.sum()
        blocks=zip(q['xs'],np.split(q['vectors'],q['ranks'].cumsum()[:-1],axis=1),weights)
    k=0.
    for X,P,w in blocks:
        Z=np.vstack([W,X]);Z-=Z@P@P.T
        k=k+w*(Z@Z.conj().T)
    return k
def full():
    rows=[];keys={}
    for r in cb.csvread(DATA/'comparison.csv'):
        if r['schedule']=='plan':keys.setdefault((r['solver'],r['background']),set()).add((r['used'],r['method']))
    table=cb.csvread(DATA/'all_bounds.csv')
    for (lv,bg),methods in keys.items():
        t=d.clock()
        subset=[r for r in table if (r['solver'],r['background'])==(lv,bg) and (r['assembly'],r['method']) in methods]
        maxima=[];idx=[]
        for f in h.FS:
            if lv=='RWG':
                inp=dict(np.load(STORE/f'input_S1_{f}_{bg}.npz'))
            else:
                inputs2={k:dict(np.load(fieldpath('S1',lv,f,k))) for k in ['empty','sphere']}
                inp=inputs(inputs2,bg)
            K=[kernel(STORE/f'{lv}_{bg}_bound',r,inp['W']) for r in subset]
            val=[]
            for chunk in np.array_split(h.CODES,33):
                M=jb.raw(f,inp,chunk).reshape(-1,198)
                def quadratic(G):
                    A=M[:,:len(G)]
                    Q=np.einsum('ij,ij->i',A@G,A.conj()).real
                    return Q.reshape(-1,10).sum(1)
                val.append(np.stack([quadratic(G) for G in K]))
            a=np.hstack(val)
            maxima.append(a.max(1));idx.append(a.argmax(1))
        for j,r in enumerate(subset):
            vals=[x[j] for x in maxima]
            b=float(r['trace'])+float(r['prior'])+20*sum(vals)
            err=abs(b-float(r['bound']))
            assert err<1.e-6 and int(b+1e-6)==int(r['cap']),(lv,bg,r,err)
            rows.append(dict(solver=lv,background=bg,assembly=r['assembly'],method=r['method'],codes=len(h.CODES)*4,
                bound=b,cap=int(b+1.e-6),error=err,argmax=' '.join(str(x[j]) for x in idx),**d.runtime(t)))
        print(lv,bg,len(subset),d.runtime(t),flush=True)
    record('rescan.csv',rows)
if __name__=='__main__':full()
