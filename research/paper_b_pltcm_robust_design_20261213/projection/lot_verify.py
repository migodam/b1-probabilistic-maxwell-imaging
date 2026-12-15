"""Re-evaluate all paired transfer controls from archived terminal arrays."""
from lots_score import extract,seal,cohort,fitpath,DATA,d,np,CONDITIONS,check_new
def verify():
    path=DATA/'lots'
    decisions=seal()
    rows=extract(path/'samples.csv')
    preds=np.load(path/'pred.npz')
    sums=extract(path/'summary.csv')
    assert len(rows)==112 and len(sums)==14
    assert check_new()<1.e-10
    seen=set();mx=0.
    for n,row in enumerate(rows):
        a,e,m=[row[k] for k in ('arm','env','method')]
        j=int(row['id'].split('_')[-1])-1
        assert (a,e,m,j) not in seen and (a,e) in CONDITIONS
        seen.add((a,e,m,j))
        key=cohort(e)
        xref=np.load(d.DATA/'offline'/('confirm.npz' if key=='confirm' else 'blind.npz'))
        assert row['id']==xref['ids'][j]
        target=np.load(d.DATA/f'offline/hold_S1_main_{key}.npz')
        chosen=decisions[e,j] if m=='G' else m
        assert row['chosen']==chosen
        est=np.load(fitpath(a,e,chosen,j))
        acc=d.geometry(est['x'].reshape(8,8,8),xref['x'][j])
        acc['training']=np.linalg.norm(est['raw'])/40.
        acc['wall']=float(est['wall_all']);acc['nfev']=len(est['hist'])
        if m=='G' and chosen=='S':
            lead=np.load(fitpath(a,e,'E',j))
            acc['wall']+=float(lead['wall_all']);acc['nfev']+=len(lead['hist'])
        for k in ('H','O'):
            for extra in ('','_obs'):
                acc[k+extra]=d.rel(preds[k][n],target[k+extra][j])
        mx=max(mx,max(abs(v-float(row[k])) for k,v in acc.items()))
        assert mx<1.e-8
        assert int(row['all'])==int(acc['H']<=.1 and acc['O']<=.1 and acc['rel']<=.45 and acc['IoU']>=.65)
    for q in sums:
        group=[r for r in rows if all(r[k]==q[k] for k in ('arm','env','method'))]
        assert len(group)==8
        for k in ('rel','IoU','H','O','inside','bg_rms','training'):
            assert abs(float(q[k])-np.median([float(r[k]) for r in group]))<1.e-10
        for k in ('nfev','wall','cpu','dual','all','all_obs'):
            assert abs(float(q[k])-sum(float(r[k]) for r in group))<1.e-9
    print('transfer rows',len(seen),'summary',len(sums),'max discrepancy',mx)
if __name__=='__main__':verify()
