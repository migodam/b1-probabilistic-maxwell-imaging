"""Check both orders against the original joint path, using sealed endpoints only."""
from tables import *
def run():
    out=[]
    for batch,cohort,n in [('blind','fresh',12),('confirm','challenge',10)]:
        rows=grade.read_csv(E/('order_'+cohort+'.csv'))
        if cohort=='challenge':rows.extend(only(grade.read_csv(E/'cross.csv'),target='t08'))
        for arm in ('PortToSoft','SoftToPort'):
            d=[]
            for r in only(rows,method=arm,reference=32):
                tgt=r['target'];q=only(rows,method=arm,target=tgt,reference=24)
                assert len(q)==1
                root=ROOT/'cross' if cohort=='challenge' and tgt=='t08' else ROOT/'stagger'/cohort
                key=ROOT/batch/'fits'/(tgt+'_SoftPort.npz')
                with np.load(key) as joint,np.load(root/'fits'/(tgt+'_'+arm+'.npz')) as z:
                    assert str(joint['sha'])==str(z['sha'])
                    diff={k+'_rel':np.linalg.norm(z[k]-joint[k])/np.linalg.norm(joint[k]) for k in ('V','x')}
                    d.append(dict(cohort=cohort,target=tgt,method=arm,old_t08=int(root.name=='cross'),
                      passed=r['pass_fine'],passed24=q[0]['pass_fine'],H1=r['H1'],H2=r['H2'],H2_24=q[0]['H2'],
                      time=r['wall'],train=r['train'],**diff))
            assert len(d)==len(set(t['target'] for t in d))==n
            out.extend(sorted(d,key=lambda x:x['target']))
            print(cohort,arm,'passes',int(sum(arr(d,'passed'))),'both',int(sum(arr(d,'passed')*arr(d,'passed24'))),
                   'max V and x change',max(arr(d,'V_rel')),max(arr(d,'x_rel')))
    save_csv(E/'order_comparison.csv',out)
if __name__=='__main__':run()
